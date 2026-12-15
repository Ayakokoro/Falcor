#include "MacrofacetGPISPass.h"
#include "Core/AssetResolver.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include "Scene/Lights/EnvMap.h"

Properties MacrofacetGPISPass::getProperties() const
{
    return serializeToProperties(mOptions);
}

void MacrofacetGPISPass::setProperties(const Properties& props)
{
    const auto known = getProperties();
    for (const auto& [key, value] : props)
        FALCOR_CHECK(known.has(key), "Unknown MacrofacetGPISPass property '{}'.", key);

    // Preserve unspecified settings and the resident grids on a seed change.
    Options options = mOptions;
    auto read = [&](std::string_view key, auto& value) { props.getTo(key, value); };
    options.serialize(read);
    applyOptions(std::move(options), props.has("sdfFile"));
}

void MacrofacetGPISPass::applyOptions(Options options, bool reload)
{
    FALCOR_CHECK(hasExtension(options.sdfFile, "gpis"), "MacrofacetGPISPass requires a tabulated .gpis asset in sdfFile.");
    FALCOR_CHECK(options.phase == "conductor" || options.phase == "ggx", "Expected phase 'conductor' or 'ggx'.");
    FALCOR_CHECK(options.tracking == "integral" || options.tracking == "delta", "Expected tracking 'integral' or 'delta'.");
    FALCOR_CHECK(std::isfinite(options.tabulatedOctreeSigma) && options.tabulatedOctreeSigma > 0.f,
                 "Octree band must be finite and positive.");
    FALCOR_CHECK(std::isfinite(length(options.sdfSunDirection)) && length(options.sdfSunDirection) > 1.e-6f,
                 "sdfSunDirection must be finite and nonzero.");
    FALCOR_CHECK(all(isfinite(options.sdfSunIrradiance)) && all(options.sdfSunIrradiance >= 0.f) &&
                 std::isfinite(options.sdfSunSkyScale) && options.sdfSunSkyScale >= 0.f,
                 "Sun irradiance and sky scale must be finite and nonnegative.");
    FALCOR_CHECK(all(options.sdfGroundAlbedo >= 0.f) && all(options.sdfGroundAlbedo <= 1.f), "Expected ground albedo in [0, 1].");
    FALCOR_CHECK(std::isfinite(options.sdfGroundHalfExtent) && options.sdfGroundHalfExtent > 0.f,
                 "Ground half extent must be finite and positive.");
    FALCOR_CHECK(options.maxBounces <= 128 && options.russianRouletteStartBounce >= 1 && options.russianRouletteStartBounce <= 128,
                 "Expected maxBounces in [0, 128] and russianRouletteStartBounce in [1, 128].");

    std::unique_ptr<TabulatedGPIS> replacement;
    if (!mpField || reload)
    {
        auto path = AssetResolver::getDefaultResolver().resolvePath(options.sdfFile);
        FALCOR_CHECK(!path.empty(), "Cannot find asset '{}'.", options.sdfFile);
        replacement = std::make_unique<TabulatedGPIS>(mpDevice, path);
    }
    auto& field = replacement ? *replacement : *mpField;
    if (options.tabulatedOctree) field.prepareOctree(mpDevice, options.tabulatedOctreeSigma);
    // The bounds depend only on the decoded grids, not the camera or octree band.
    if (options.tracking == "delta" && (replacement || !mpMajorants))
        mpMajorants = field.buildMacroMajorants(mpDevice);
    else if (replacement)
        mpMajorants.reset();
    if (replacement) mpField = std::move(replacement);
    if (mOptions.shaderballReference != options.shaderballReference) mpTrace.reset();
    mOptions = std::move(options);
    mReset = true;
    mError.clear();
}

RenderPassReflection MacrofacetGPISPass::reflect(const CompileData&)
{
    RenderPassReflection r;
    const auto flags = ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource;
    r.addOutput("color", "Linear HDR radiance").texture2D().format(ResourceFormat::RGBA32Float).bindFlags(flags);
    r.addOutput("coverage", "Primary GPIS collision, excluding the ground")
        .flags(RenderPassReflection::Field::Flags::Optional).texture2D().format(ResourceFormat::R32Float).bindFlags(flags);
    return r;
}

void MacrofacetGPISPass::setScene(RenderContext*, const ref<Scene>& scene)
{
    mpScene = scene;
    mReset = true;
}

void MacrofacetGPISPass::execute(RenderContext* context, const RenderData& data)
{
    auto output = data.getTexture("color");
    auto coverage = data.getTexture("coverage");
    if (!mpScene || !mpScene->getCamera())
    {
        context->clearUAV(output->getUAV().get(), float4(0.f));
        if (coverage) context->clearUAV(coverage->getUAV().get(), float4(0.f));
        return;
    }
    const bool useEnv = !mOptions.shaderballReference && mOptions.sdfUseSceneEnvMap && mpScene->getEnvMap();
    const bool delta = mOptions.tracking == "delta";
    if (!mpTrace || mUseEnvMap != useEnv || mWriteCoverage != bool(coverage) || delta != mDelta)
    {
        DefineList defines;
        if (useEnv) defines.add("MACRO_ENV", "1");
        if (coverage) defines.add("MACRO_COVERAGE", "1");
        if (delta) defines.add("MACRO_DELTA", "1");
        if (mOptions.shaderballReference) defines.add("GPIS_SHADERBALL_REFERENCE", "1");
        mpTrace = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/MacrofacetGPIS.cs.slang", "main", defines);
        mUseEnvMap = useEnv;
        mWriteCoverage = bool(coverage);
        mDelta = delta;
        mReset = true;
    }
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
    auto root = mpTrace->getRootVar();
    mpField->bind(root["gField"]);
    if (delta) root["gMajorants"] = mpMajorants;
    if (useEnv) mpScene->getEnvMap()->bindShaderData(root["gSceneEnvMap"]);
    root["gOutput"] = output;
    if (coverage) root["gCoverage"] = coverage;
    auto cb = root["CB"];
    cb["gFrameDim"] = dims;
    cb["gCameraPosition"] = camera.posW;
    cb["gCameraU"] = camera.cameraU;
    cb["gCameraV"] = camera.cameraV;
    cb["gCameraW"] = camera.cameraW;
    cb["gSeed"] = mOptions.seed + mFrameIndex;
    cb["gFieldBandSigma"] = mOptions.tabulatedOctree ? mOptions.tabulatedOctreeSigma : 0.f;
    cb["gSunDirection"] = normalize(mOptions.sdfSunDirection);
    cb["gSunIrradiance"] = mOptions.sdfSunEnabled ? mOptions.sdfSunIrradiance : float3(0.f);
    cb["gSunSkyScale"] = mOptions.sdfSunSkyScale;
    cb["gGroundAlbedo"] = mOptions.sdfGroundAlbedo;
    cb["gGroundHalfExtent"] = mOptions.sdfGroundEnabled ? mOptions.sdfGroundHalfExtent : 0.f;
    cb["gSdfPrimaryAlbedo"] = uint32_t(mOptions.sdfPrimaryAlbedo);
    cb["gSdfPrimaryDistance"] = uint32_t(mOptions.sdfPrimaryDistance);
    cb["gUseRussianRoulette"] = uint32_t(mOptions.useRussianRoulette);
    cb["gRussianRouletteStartBounce"] = mOptions.russianRouletteStartBounce;
    cb["gMaxBounces"] = mOptions.maxBounces;
    cb["gSdfDirectOnly"] = uint32_t(mOptions.sdfDirectOnly);
    cb["gPhase"] = uint32_t(mOptions.phase == "ggx");
    mpTrace->execute(context, uint3(dims, 1));
    ++mFrameIndex;
}

void MacrofacetGPISPass::renderUI(Gui::Widgets& w)
{
    Options o = mOptions;
    w.text(o.sdfFile.filename().string());
    static const Gui::DropdownList phases = {{0, "Conductor"}, {1, "GGX"}};
    uint32_t phase = uint32_t(o.phase == "ggx");
    bool changed = w.dropdown("Phase", phases, phase);
    o.phase = phase ? "ggx" : "conductor";
    static const Gui::DropdownList trackers = {{0, "Optical depth integral"}, {1, "Delta / ratio tracking"}};
    uint32_t tracking = uint32_t(o.tracking == "delta");
    changed |= w.dropdown("Tracking", trackers, tracking);
    o.tracking = tracking ? "delta" : "integral";
    w.tooltip("Delta tracking for free flights and ratio tracking for sunlight. Uses cached 4x4x4 extinction bounds.");
    changed |= w.var("Max bounces", o.maxBounces, 0u, 128u);
    changed |= w.checkbox("Russian roulette", o.useRussianRoulette);
    if (o.useRussianRoulette) changed |= w.var("Start bounce", o.russianRouletteStartBounce, 1u, 128u);
    changed |= w.checkbox("Sparse octree", o.tabulatedOctree);
    if (o.tabulatedOctree)
    {
        changed |= w.var("Octree band (sigma)", o.tabulatedOctreeSigma, 1.f, 32.f, .5f);
        w.tooltip("Changing the cutoff rebuilds the octree. Smaller values can discard more optical depth.");
    }
    changed |= w.checkbox("Directional sunlight", o.sdfSunEnabled);
    if (o.sdfSunEnabled)
    {
        changed |= w.var("Towards sun", o.sdfSunDirection, -1.f, 1.f, .01f);
        changed |= w.var("Sun irradiance", o.sdfSunIrradiance, 0.f, 100.f, .05f);
    }
    changed |= w.checkbox("Use scene environment", o.sdfUseSceneEnvMap);
    changed |= w.var("Sky fill", o.sdfSunSkyScale, 0.f, 10.f, .01f);
    changed |= w.checkbox("Ground", o.sdfGroundEnabled);
    if (o.sdfGroundEnabled) changed |= w.var("Ground albedo", o.sdfGroundAlbedo, 0.f, 1.f, .01f);
    changed |= w.checkbox("Direct sunlight only", o.sdfDirectOnly);
    changed |= w.checkbox("Show primary albedo", o.sdfPrimaryAlbedo);
    if (o.sdfPrimaryAlbedo) changed |= w.checkbox("Primary distance in alpha", o.sdfPrimaryDistance);
    if (changed)
    {
        try { applyOptions(std::move(o), false); }
        catch (const std::exception& e) { mError = e.what(); }
    }
    if (!mError.empty()) w.text(mError);
}
