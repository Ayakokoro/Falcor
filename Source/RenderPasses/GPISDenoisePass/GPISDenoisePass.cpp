#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "RenderGraph/RenderPassStandardFlags.h"

using namespace Falcor;

namespace
{
const ResourceBindFlags kAccess = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
constexpr const char* kInputs[] = {"color", "normalDepth", "albedoRoughness", "hitInfo"};
constexpr const char* kHistory[] = {"moments", "normalCloud", "material", "groundMetal"};
}

class GPISDenoisePass : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(GPISDenoisePass, "GPISDenoisePass", "Statistical first-hit filtering for static GPIS views.");

    static ref<GPISDenoisePass> create(ref<Device> device, const Properties& props)
    {
        return make_ref<GPISDenoisePass>(device, props);
    }

    GPISDenoisePass(ref<Device> device, const Properties& props) : RenderPass(device)
    {
        setProperties(props);
        mpAccumulate = ComputePass::create(mpDevice, "RenderPasses/GPISDenoisePass/Accumulate.cs.slang", "main");
        mpFilter = ComputePass::create(mpDevice, "RenderPasses/GPISDenoisePass/Filter.cs.slang", "main");
    }

    Properties getProperties() const override
    {
        Properties result;
        result["mode"] = std::string(mGuided ? "guided" : "plain");
        result["iterations"] = mIterations;
        result["strength"] = mStrength;
        result["luminanceSigma"] = mLuminanceSigma;
        return result;
    }

    void setProperties(const Properties& props) override
    {
        const auto known = getProperties();
        for (const auto& [key, value] : props)
            FALCOR_CHECK(known.has(key), "Unknown GPISDenoisePass property '{}'.", key);
        std::string mode = mGuided ? "guided" : "plain";
        auto iterations = mIterations;
        float strength = mStrength, sigma = mLuminanceSigma;
        props.getTo("mode", mode);
        props.getTo("iterations", iterations);
        props.getTo("strength", strength);
        props.getTo("luminanceSigma", sigma);
        FALCOR_CHECK(mode == "guided" || mode == "plain", "Expected mode guided or plain.");
        FALCOR_CHECK(iterations >= 1 && iterations <= 5, "Expected 1 to 5 iterations.");
        FALCOR_CHECK(strength >= 0.f && strength <= 1.f, "Expected strength in [0, 1].");
        FALCOR_CHECK(sigma >= .1f && sigma <= 10.f, "Expected luminanceSigma in [0.1, 10].");
        // Only the reconstruction changes. Nothing filtered ever feeds the history.
        mGuided = mode == "guided";
        mIterations = iterations;
        mStrength = strength;
        mLuminanceSigma = sigma;
    }

    RenderPassReflection reflect(const CompileData&) override
    {
        RenderPassReflection r;
        for (const auto* name : kInputs)
            r.addInput(name, "Current GPIS sample").texture2D().bindFlags(ResourceBindFlags::ShaderResource);
        r.addOutput("output", "Denoised linear HDR").texture2D().format(ResourceFormat::RGBA32Float).bindFlags(kAccess);
        r.addOutput("raw", "Unfiltered linear sample mean").texture2D().format(ResourceFormat::RGBA32Float).bindFlags(kAccess);
        return r;
    }

    void compile(RenderContext*, const CompileData&) override { mCount = 0; }
    void onHotReload(HotReloadFlags) override { mCount = 0; }
    void setScene(RenderContext*, const ref<Scene>& scene) override
    {
        mpScene = scene;
        mCount = 0;
    }

    void renderUI(Gui::Widgets& w) override
    {
        w.checkbox("First-hit guidance", mGuided);
        w.var("Iterations", mIterations, 1u, 5u);
        w.var("Strength", mStrength, 0.f, 1.f, .01f);
        w.var("Luminance sigma", mLuminanceSigma, .1f, 10.f, .05f);
        w.text("Static accumulation: " + std::to_string(mCount) + " spp");
        if (w.button("Reset history")) mCount = 0;
    }

    void execute(RenderContext* context, const RenderData& data) override
    {
        const auto output = data.getTexture("output");
        const auto raw = data.getTexture("raw");
        const uint2 size(output->getWidth(), output->getHeight());
        for (const auto* name : kInputs)
        {
            auto t = data.getTexture(name);
            FALCOR_CHECK(t && t->getWidth() == size.x && t->getHeight() == size.y, "Invalid GPIS input '{}'.", name);
        }
        if (any(size != mSize)) resize(size);
        if (data.getDictionary().getValue(kRenderPassRefreshFlags, RenderPassRefreshFlags::None) != RenderPassRefreshFlags::None ||
            sceneChanged())
            mCount = 0;

        auto accumulate = mpAccumulate->getRootVar();
        for (const auto* name : kInputs) accumulate[name] = data.getTexture(name);
        accumulate["CB"]["size"] = size;
        accumulate["CB"]["previous"] = mCount;
        accumulate["sum"] = mpSum;
        accumulate["raw"] = raw;
        for (size_t i = 0; i < std::size(kHistory); ++i) accumulate[kHistory[i]] = mHistory[i];
        mpAccumulate->execute(context, uint3(size, 1));
        ++mCount;

        auto filter = mpFilter->getRootVar();
        filter["raw"] = raw;
        filter["hitInfo"] = data.getTexture("hitInfo");
        for (size_t i = 0; i < std::size(kHistory); ++i) filter[kHistory[i]] = mHistory[i];
        auto cb = filter["CB"];
        cb["size"] = size;
        cb["samples"] = mCount;
        cb["guided"] = uint32_t(mGuided);
        cb["strength"] = mStrength;
        cb["luminanceSigma"] = mLuminanceSigma;
        for (uint32_t i = 0; i < mIterations; ++i)
        {
            const bool last = i + 1 == mIterations;
            cb["stride"] = 1u << i;
            cb["last"] = uint32_t(last);
            filter["source"] = i == 0 ? raw : mPingPong[(i - 1) % 2];
            filter["result"] = last ? output : mPingPong[i % 2];
            mpFilter->execute(context, uint3(size, 1));
        }
    }

private:
    bool sceneChanged() const
    {
        if (!mpScene) return false;
        const auto updates = mpScene->getUpdates();
        if ((updates & ~IScene::UpdateFlags::CameraPropertiesChanged) != IScene::UpdateFlags::None) return true;
        if (!is_set(updates, IScene::UpdateFlags::CameraPropertiesChanged)) return false;
        const auto ignored = Camera::Changes::Jitter | Camera::Changes::History;
        return (mpScene->getCamera()->getChanges() & ~ignored) != Camera::Changes::None;
    }

    void resize(uint2 size)
    {
        auto texture = [&](ResourceFormat format = ResourceFormat::RGBA32Float)
        {
            return mpDevice->createTexture2D(size.x, size.y, format, 1, 1, nullptr, kAccess);
        };
        mpSum = texture();
        for (auto& t : mPingPong) t = texture();
        for (size_t i = 0; i < std::size(kHistory); ++i)
            mHistory[i] = texture(i == 3 ? ResourceFormat::RG32Float : ResourceFormat::RGBA32Float);
        mSize = size;
        mCount = 0;
    }

    ref<Scene> mpScene;
    ref<ComputePass> mpAccumulate, mpFilter;
    ref<Texture> mpSum, mHistory[std::size(kHistory)], mPingPong[2];
    uint2 mSize = uint2(0);
    uint32_t mCount = 0, mIterations = 4;
    float mStrength = 1.f, mLuminanceSigma = 2.5f;
    bool mGuided = true;
};

extern "C" FALCOR_API_EXPORT void registerPlugin(PluginRegistry& registry)
{
    registry.registerClass<RenderPass, GPISDenoisePass>();
}

