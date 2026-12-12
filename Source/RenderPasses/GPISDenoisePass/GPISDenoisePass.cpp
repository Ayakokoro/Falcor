#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include <algorithm>
#include <string_view>

using namespace Falcor;

namespace
{
const ResourceBindFlags kAccess = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
constexpr const char* kInputs[] = {"color", "normalDepth", "albedoRoughness", "hitInfo"};
constexpr const char* kHistory[] = {"moments", "normalCloud", "material", "groundMetal"};
constexpr const char* kStatistics[] = {"statDepth0", "statDepth1", "statDiag", "statCross", "statNormal"};
constexpr const char* kModes[] = {"plain", "guided", "stat-depth", "stat-normal", "stat-specular"};
constexpr uint32_t kFirstStatMode = 2;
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
    }

    Properties getProperties() const override
    {
        Properties result;
        result["mode"] = std::string(kModes[mMode]);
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
        std::string mode = kModes[mMode];
        auto iterations = mIterations;
        float strength = mStrength, sigma = mLuminanceSigma;
        props.getTo("mode", mode);
        props.getTo("iterations", iterations);
        props.getTo("strength", strength);
        props.getTo("luminanceSigma", sigma);
        const auto it = std::find(std::begin(kModes), std::end(kModes), mode);
        FALCOR_CHECK(it != std::end(kModes), "Expected plain, guided, stat-depth, stat-normal or stat-specular.");
        FALCOR_CHECK(iterations >= 1 && iterations <= 5, "Expected 1 to 5 iterations.");
        FALCOR_CHECK(strength >= 0.f && strength <= 1.f, "Expected strength in [0, 1].");
        FALCOR_CHECK(sigma >= .1f && sigma <= 10.f, "Expected luminanceSigma in [0.1, 10].");
        // Only the reconstruction changes. Nothing filtered ever feeds the history.
        mMode = uint32_t(it - std::begin(kModes));
        mIterations = iterations;
        mStrength = strength;
        mLuminanceSigma = sigma;
    }

    RenderPassReflection reflect(const CompileData&) override
    {
        RenderPassReflection r;
        for (const auto* name : kInputs)
            r.addInput(name, "Current GPIS sample").texture2D().bindFlags(ResourceBindFlags::ShaderResource);
        for (const auto* name : kStatistics)
            r.addInput(name, "Deterministic GPIS statistics").flags(RenderPassReflection::Field::Flags::Optional)
                .texture2D().format(ResourceFormat::RGBA16Float).bindFlags(ResourceBindFlags::ShaderResource);
        r.addOutput("output", "Denoised linear HDR").texture2D().format(ResourceFormat::RGBA32Float).bindFlags(kAccess);
        r.addOutput("raw", "Unfiltered linear sample mean").texture2D().format(ResourceFormat::RGBA32Float).bindFlags(kAccess);
        return r;
    }

    void compile(RenderContext*, const CompileData& data) override
    {
        mCount = 0;
        mHasStatistics = std::all_of(std::begin(kStatistics), std::end(kStatistics),
                                     [&](const char* name) { return data.connectedResources.getField(name) != nullptr; });
    }
    void onHotReload(HotReloadFlags) override { mCount = 0; }
    void setScene(RenderContext*, const ref<Scene>& scene) override
    {
        mpScene = scene;
        mCount = 0;
    }

    void renderUI(Gui::Widgets& w) override
    {
        static const Gui::DropdownList basic = {{0, "Color only"}, {1, "Sampled first hit"}};
        static const Gui::DropdownList all = {
            basic[0], basic[1], {2, "Depth distribution"}, {3, "Depth + normals"}, {4, "Depth + normals + specular"}
        };
        w.dropdown("Guidance", mHasStatistics ? all : basic, mMode);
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
        auto checkInput = [&](const char* name)
        {
            auto t = data.getTexture(name);
            FALCOR_CHECK(t && t->getWidth() == size.x && t->getHeight() == size.y, "Invalid GPIS input '{}'.", name);
        };
        for (const auto* name : kInputs) checkInput(name);

        // Keep the legacy filter free of extra SRVs and registers. Only compile
        // the requested variant and reuse it across interactive mode switches.
        const uint32_t level = mMode < kFirstStatMode ? 0u : mMode - kFirstStatMode + 1u;
        if (level)
        {
            for (const auto* name : kStatistics) checkInput(name);
        }
        auto& pass = mFilters[level];
        if (!pass)
        {
            DefineList defines;
            if (level) defines.add("GPIS_STAT_LEVEL", std::to_string(level));
            pass = ComputePass::create(mpDevice, "RenderPasses/GPISDenoisePass/Filter.cs.slang", "main", defines);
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

        auto filter = pass->getRootVar();
        filter["raw"] = raw;
        filter["hitInfo"] = data.getTexture("hitInfo");
        if (level)
        {
            filter["moments"] = mHistory[0];
            for (const auto* name : kStatistics)
            {
                if (level == 1u && std::string_view(name) == "statNormal") continue;
                filter[name] = data.getTexture(name);
            }
        }
        else
        {
            for (size_t i = 0; i < std::size(kHistory); ++i) filter[kHistory[i]] = mHistory[i];
        }
        auto cb = filter["CB"];
        cb["size"] = size;
        cb["samples"] = mCount;
        cb["guided"] = uint32_t(mMode != 0u);
        cb["strength"] = mStrength;
        cb["luminanceSigma"] = mLuminanceSigma;
        for (uint32_t i = 0; i < mIterations; ++i)
        {
            const bool last = i + 1 == mIterations;
            cb["stride"] = 1u << i;
            cb["last"] = uint32_t(last);
            filter["source"] = i == 0 ? raw : mPingPong[(i - 1) % 2];
            filter["result"] = last ? output : mPingPong[i % 2];
            pass->execute(context, uint3(size, 1));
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
    ref<ComputePass> mpAccumulate, mFilters[1 + std::size(kModes) - kFirstStatMode];
    ref<Texture> mpSum, mHistory[std::size(kHistory)], mPingPong[2];
    uint2 mSize = uint2(0);
    uint32_t mCount = 0, mIterations = 4;
    float mStrength = 1.f, mLuminanceSigma = 2.5f;
    uint32_t mMode = 1;
    bool mHasStatistics = false;
};

extern "C" FALCOR_API_EXPORT void registerPlugin(PluginRegistry& registry)
{
    registry.registerClass<RenderPass, GPISDenoisePass>();
}

