#include "FlatWeavePass.h"
#include "Core/AssetResolver.h"
#include "RenderGraph/RenderPassStandardFlags.h"

Properties FlatWeavePass::getProperties() const
{
    return serializeToProperties(mOptions);
}

void FlatWeavePass::setProperties(const Properties& props)
{
    const auto known = getProperties();
    for (const auto& [key, value] : props)
        FALCOR_CHECK(known.has(key), "Unknown FlatWeavePass property '{}'.", key);

    Options options = mOptions;
    auto read = [&](std::string_view key, auto& value) { props.getTo(key, value); };
    options.serialize(read);
    applyOptions(std::move(options), props.has("atlasFile"));
}

void FlatWeavePass::applyOptions(Options options, bool reload)
{
    FALCOR_CHECK(std::isfinite(options.beta) && options.beta >= 0.f, "Expected a finite nonnegative beta.");
    const float len = length(options.sdfSunDirection);
    FALCOR_CHECK(std::isfinite(len) && len > 1.e-6f, "Expected a finite nonzero sun direction.");
    FALCOR_CHECK(all(isfinite(options.sdfSunIrradiance)) && all(options.sdfSunIrradiance >= 0.f),
                 "Expected finite nonnegative sun irradiance.");

    // Keep the original atlas and parameters on a failed replacement.
    if (reload || !mpAtlas)
    {
        FALCOR_CHECK(!options.atlasFile.empty() && hasExtension(options.atlasFile, "png"),
                     "FlatWeavePass needs a two-panel PNG atlasFile.");
        auto path = AssetResolver::getDefaultResolver().resolvePath(options.atlasFile);
        FALCOR_CHECK(!path.empty(), "Cannot find weave atlas '{}'.", options.atlasFile);
        auto atlas = Texture::createFromFile(mpDevice, path, false, true);
        FALCOR_CHECK(atlas && isSrgbFormat(atlas->getFormat()) && atlas->getWidth() % 2 == 0,
                     "Expected an even-width RGB(A) sRGB atlas '{}'.", path);
        mpAtlas = std::move(atlas);
    }
    mOptions = std::move(options);
    mError.clear();
    mReset = true;
}

RenderPassReflection FlatWeavePass::reflect(const CompileData&)
{
    RenderPassReflection r;
    const auto flags = ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource;
    r.addOutput("color", "Flat weave albedo or direct radiance").texture2D().format(ResourceFormat::RGBA32Float).bindFlags(flags);
    return r;
}

void FlatWeavePass::setScene(RenderContext*, const ref<Scene>& scene)
{
    mpScene = scene;
    mReset = true;
}

void FlatWeavePass::execute(RenderContext* context, const RenderData& data)
{
    auto output = data.getTexture("color");
    if (!mpScene || !mpScene->getCamera())
    {
        context->clearUAV(output->getUAV().get(), float4(0.f));
        return;
    }

    if (!mpPass)
        mpPass = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/FlatWeave.cs.slang", "main");
    if (mReset)
    {
        auto& dict = data.getDictionary();
        auto flags = dict.getValue(kRenderPassRefreshFlags, RenderPassRefreshFlags::None);
        dict[kRenderPassRefreshFlags] = flags | RenderPassRefreshFlags::RenderOptionsChanged;
        mFrameIndex = 0;
        mReset = false;
    }

    const auto& camera = mpScene->getCamera()->getData();
    uint2 dims(output->getWidth(), output->getHeight());
    auto root = mpPass->getRootVar();
    root["gAtlas"] = mpAtlas;
    root["gOutput"] = output;
    auto cb = root["CB"];
    cb["gFrameDim"] = dims;
    cb["gPanelSize"] = int2(mpAtlas->getWidth() / 2, mpAtlas->getHeight());
    cb["gCameraPosition"] = camera.posW;
    cb["gCameraU"] = camera.cameraU;
    cb["gCameraV"] = camera.cameraV;
    cb["gCameraW"] = camera.cameraW;
    cb["gSeed"] = mOptions.seed + mFrameIndex;
    cb["gBeta"] = mOptions.beta;
    cb["gSunDirection"] = normalize(mOptions.sdfSunDirection);
    cb["gSunIrradiance"] = mOptions.sdfSunEnabled ? mOptions.sdfSunIrradiance : float3(0.f);
    cb["gPrimaryAlbedo"] = uint32_t(mOptions.sdfPrimaryAlbedo || mOptions.sdfPrimaryDistance);
    cb["gPrimaryDistance"] = uint32_t(mOptions.sdfPrimaryDistance);
    mpPass->execute(context, uint3(dims, 1));
    ++mFrameIndex;
}

void FlatWeavePass::renderUI(Gui::Widgets& w)
{
    Options o = mOptions;
    w.text(fmt::format("Print resolution: {} x {}", mpAtlas->getWidth() / 2, mpAtlas->getHeight()));
    bool changed = w.var("Angular response (beta)", o.beta, 0.f, 64.f, .01f);
    w.tooltip("Zero mixes the two prints equally. Larger values select a print more sharply across the folds.");
    if (w.checkbox("Show primary albedo", o.sdfPrimaryAlbedo))
    {
        if (!o.sdfPrimaryAlbedo) o.sdfPrimaryDistance = false;
        changed = true;
    }
    if (o.sdfPrimaryAlbedo)
        changed |= w.checkbox("Primary distance in alpha", o.sdfPrimaryDistance);
    else
    {
        changed |= w.checkbox("Directional sunlight", o.sdfSunEnabled);
        if (o.sdfSunEnabled)
        {
            changed |= w.var("Towards sun", o.sdfSunDirection, -1.f, 1.f, .01f);
            changed |= w.var("Sun irradiance", o.sdfSunIrradiance, 0.f, 100.f, .05f);
        }
    }
    if (changed)
    {
        try { applyOptions(std::move(o), false); }
        catch (const std::exception& e) { mError = e.what(); }
    }
    if (!mError.empty()) w.text(mError);
}
