#include "MacrofacetGPISPass.h"
#include "Core/AssetResolver.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include "Scene/Lights/EnvMap.h"

namespace
{
// Keep the indices in sync with gPhase in MacrofacetGPIS.cs.slang.
constexpr const char* kPhases[] = {"conductor", "ggx", "lambert", "ggxFixed"};

uint32_t phaseIndex(const std::string& phase)
{
    for (uint32_t i = 0; i < std::size(kPhases); ++i)
        if (phase == kPhases[i]) return i;
    FALCOR_THROW("Expected phase 'conductor', 'ggx', 'lambert' or 'ggxFixed'.");
}
}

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
    const bool vdb = hasExtension(options.sdfFile, "vdb");
    FALCOR_CHECK(vdb || hasExtension(options.sdfFile, "gpis"), "Expected a tabulated .gpis or a filtered mesh .vdb.");
    phaseIndex(options.phase);
    FALCOR_CHECK(all(options.sdfFixedAlbedo == float3(-1.f)) ||
                 (all(options.sdfFixedAlbedo >= 0.f) && all(options.sdfFixedAlbedo <= 1.f)),
                 "Expected sdfFixedAlbedo in [0, 1] or (-1, -1, -1) for the asset material.");
    FALCOR_CHECK(options.sdfRoughness >= 0.f && options.sdfRoughness <= 1.f &&
                 options.sdfMetallic >= 0.f && options.sdfMetallic <= 1.f,
                 "Expected sdfRoughness and sdfMetallic in [0, 1].");
    FALCOR_CHECK(options.tracking == "integral" || options.tracking == "delta" || options.tracking == "fixed",
                 "Expected tracking 'integral', 'delta' or 'fixed'.");
    FALCOR_CHECK(!vdb || options.tracking == "integral", "Delta tracking requires tabulated majorants. Use integral for VDB.");
    FALCOR_CHECK(options.vdbStepsPerCell >= 1 && options.vdbStepsPerCell <= 128, "Expected vdbStepsPerCell in [1, 128].");
    FALCOR_CHECK(std::isfinite(options.tabulatedOctreeSigma) && options.tabulatedOctreeSigma > 0.f,
                 "Octree band must be finite and positive.");
    FALCOR_CHECK(options.tabulatedOctreeLeafSize == 1 || options.tabulatedOctreeLeafSize == 4,
                 "tabulatedOctreeLeafSize must be 1 or 4.");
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

    std::unique_ptr<SdfField> replacement;
    if (!mpField || reload)
    {
        auto path = AssetResolver::getDefaultResolver().resolvePath(options.sdfFile);
        FALCOR_CHECK(!path.empty(), "Cannot find asset '{}'.", options.sdfFile);
        replacement = std::make_unique<SdfField>(mpDevice, path, "sdf", true);
        if (vdb)
        {
            auto level = replacement->level(mpDevice, true);
            FALCOR_CHECK(level && !level->hasSpatialFit() && replacement->material(mpDevice, true),
                         "Macrofacet VDB requires a scalar filtered mesh GPIS with cell albedo.");
        }
    }
    auto& field = replacement ? *replacement : *mpField;
    FALCOR_CHECK(options.weaveMode <= 4, "Expected weaveMode in [0, 4].");
    FALCOR_CHECK(options.jointMaterialMode <= 2, "Expected jointMaterialMode in [0, 2].");
    if (field.tabulated() && field.tabulated()->hasJointGrid())
    {
        options.tracking = "fixed";
        options.phase = "lambert";
    }
    if (field.tabulated() && field.tabulated()->hasWeave())
        FALCOR_CHECK(options.tracking == "fixed" && options.phase == "lambert",
                     "The lenticular sheet requires tracking='fixed' and phase='lambert'.");
    if (options.tabulatedOctree && field.tabulated())
        field.tabulated()->prepareOctree(mpDevice, options.tabulatedOctreeSigma, options.tabulatedOctreeLeafSize);
    // The bounds depend only on the decoded grids, not the camera or octree band.
    if (options.tracking != "integral" && (replacement || !mpMajorants || mOptions.tracking != options.tracking))
        mpMajorants = field.tabulated()->buildMacroMajorants(mpDevice, options.tracking == "fixed");
    else if (replacement || options.tracking == "integral")
        mpMajorants.reset();
    if (mOptions.tracking != options.tracking) mpTrace.reset();
    if (replacement)
    {
        // VDB files can switch between scalar and signed local statistics.
        mpTrace.reset();
        mpField = std::move(replacement);
    }
    if (mOptions.shaderballReference != options.shaderballReference || mOptions.jointClipToBounds != options.jointClipToBounds ||
        vdb != hasExtension(mOptions.sdfFile, "vdb"))
        mpTrace.reset();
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
    r.addOutput("firstHit", "First GPIS collision albedo and coverage, excluding the ground")
        .flags(RenderPassReflection::Field::Flags::Optional).texture2D().format(ResourceFormat::RGBA32Float).bindFlags(flags);
    r.addOutput("visibilityPair", "Primary hit, front-facing sun transmission A, probe transmission B, A * B")
        .flags(RenderPassReflection::Field::Flags::Optional).texture2D().format(ResourceFormat::RGBA32Float).bindFlags(flags);
    r.addOutput("cosinePair", "Visible cosines A and B, unoccluded cosines A and B")
        .flags(RenderPassReflection::Field::Flags::Optional).texture2D().format(ResourceFormat::RGBA32Float).bindFlags(flags);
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
    auto firstHit = data.getTexture("firstHit");
    auto visibilityPair = data.getTexture("visibilityPair");
    auto cosinePair = data.getTexture("cosinePair");
    FALCOR_CHECK(bool(visibilityPair) == bool(cosinePair), "Connect visibilityPair and cosinePair together.");
    if (visibilityPair)
    {
        FALCOR_CHECK(mOptions.sdfSunEnabled && !mOptions.shaderballReference && !mOptions.sdfPrimaryAlbedo && !mOptions.sdfPrimaryNormals &&
                     !mpField->tabulated() && mOptions.phase != "conductor",
                     "Visibility probes require a sunlit mesh SDF and a sampled normal (Lambert or GGX).");
        FALCOR_CHECK(std::isfinite(length(mOptions.sdfProbeDirection)) && length(mOptions.sdfProbeDirection) > 1.e-6f,
                     "sdfProbeDirection must be a finite, nonzero direction.");
    }
    if (!mpScene || !mpScene->getCamera())
    {
        context->clearUAV(output->getUAV().get(), float4(0.f));
        if (coverage) context->clearUAV(coverage->getUAV().get(), float4(0.f));
        if (firstHit) context->clearUAV(firstHit->getUAV().get(), float4(0.f));
        if (visibilityPair) context->clearUAV(visibilityPair->getUAV().get(), float4(0.f));
        if (cosinePair) context->clearUAV(cosinePair->getUAV().get(), float4(0.f));
        return;
    }
    const bool useEnv = !mOptions.shaderballReference && mOptions.sdfUseSceneEnvMap && mpScene->getEnvMap();
    const bool delta = mOptions.tracking != "integral";
    if (!mpTrace || mUseEnvMap != useEnv || mWriteCoverage != bool(coverage) || mWriteFirstHit != bool(firstHit) ||
        mWriteVisibilityPair != bool(visibilityPair) || delta != mDelta)
    {
        DefineList defines;
        if (useEnv) defines.add("MACRO_ENV", "1");
        if (coverage) defines.add("MACRO_COVERAGE", "1");
        if (firstHit) defines.add("MACRO_FIRST_HIT", "1");
        if (visibilityPair) defines.add("GPIS_VISIBILITY_PAIR", "1");
        if (!mpField->tabulated()) defines.add("MACRO_VDB", "1");
        else if (mpField->tabulated()->hasWeave()) defines.add("GPIS_WEAVE", "1");
        else if (mpField->tabulated()->hasJointGrid())
        {
            defines.add("GPIS_JOINT", "1");
            if (mOptions.jointClipToBounds) defines.add("GPIS_JOINT_CLIP", "1");
        }
        if (!mpField->tabulated() && mpField->level(mpDevice, true)->hasSignedPhase())
            defines.add("GPIS_SIGNED_PHASE", "1");
        if (delta) defines.add("MACRO_DELTA", "1");
        if (mOptions.tracking == "fixed") defines.add("MACRO_FIXED_DELTA", "1");
        if (mOptions.shaderballReference) defines.add("GPIS_SHADERBALL_REFERENCE", "1");
        mpTrace = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/MacrofacetGPIS.cs.slang", "main", defines);
        mUseEnvMap = useEnv;
        mWriteCoverage = bool(coverage);
        mWriteFirstHit = bool(firstHit);
        mWriteVisibilityPair = bool(visibilityPair);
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
    if (mpField->tabulated())
    {
        mpField->bind(root["gField"]);
        if (mpField->tabulated()->hasWeave())
            mpField->tabulated()->bindWeave(root, mOptions.weaveMode, mOptions.weaveDual);
        if (mpField->tabulated()->hasJointGrid())
            mpField->tabulated()->bindJoint(root, mOptions.jointMaterialMode);
    }
    else
    {
        mpField->level(mpDevice, true)->bind(root["gField"]);
        mpField->material(mpDevice, true)->bind(root["gSdfMaterial"], false, true);
    }
    if (delta) root["gMajorants"] = mpMajorants;
    if (useEnv) mpScene->getEnvMap()->bindShaderData(root["gSceneEnvMap"]);
    root["gOutput"] = output;
    if (coverage) root["gCoverage"] = coverage;
    if (firstHit) root["gFirstHit"] = firstHit;
    auto cb = root["CB"];
    if (visibilityPair)
    {
        root["gVisibilityPair"] = visibilityPair;
        root["gCosinePair"] = cosinePair;
        cb["gProbeDirection"] = normalize(mOptions.sdfProbeDirection);
    }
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
    cb["gSdfPrimaryAlbedo"] = uint32_t(mOptions.sdfPrimaryAlbedo || mOptions.sdfPrimaryNormals);
    cb["gSdfPrimaryDistance"] = uint32_t(mOptions.sdfPrimaryDistance || mOptions.sdfPrimaryNormals);
    cb["gSdfPrimaryNormals"] = uint32_t(mOptions.sdfPrimaryNormals);
    cb["gUseRussianRoulette"] = uint32_t(mOptions.useRussianRoulette);
    cb["gRussianRouletteStartBounce"] = mOptions.russianRouletteStartBounce;
    cb["gMaxBounces"] = mOptions.maxBounces;
    cb["gSdfDirectOnly"] = uint32_t(mOptions.sdfDirectOnly);
    cb["gPhase"] = phaseIndex(mOptions.phase);
    cb["gSdfFixedAlbedo"] = mOptions.sdfFixedAlbedo;
    cb["gSdfFrostbiteDiffuse"] = uint32_t(mOptions.sdfFrostbiteDiffuse);
    cb["gSdfFixedRM"] = float2(mOptions.sdfRoughness, mOptions.sdfMetallic);
    cb["gVdbStepsPerCell"] = mOptions.vdbStepsPerCell;
    mpTrace->execute(context, uint3(dims, 1));
    ++mFrameIndex;
}

void MacrofacetGPISPass::renderUI(Gui::Widgets& w)
{
    Options o = mOptions;
    w.text(o.sdfFile.filename().string());
    static const Gui::DropdownList phases = {{0, "Conductor"}, {1, "GGX"}, {2, "Lambert"}, {3, "GGX (fixed)"}};
    uint32_t phase = phaseIndex(o.phase);
    const bool weave = mpField->tabulated() && mpField->tabulated()->hasWeave();
    const bool joint = mpField->tabulated() && mpField->tabulated()->hasJointGrid();
    bool changed = joint ? mpField->tabulated()->editJoint(w, o.jointMaterialMode) :
                   weave ? TabulatedGPIS::editWeave(w, o.weaveMode, o.weaveDual) : w.dropdown("Phase", phases, phase);
    o.phase = kPhases[phase];
    if (o.phase == "ggx" || o.phase == "ggxFixed")
        changed |= w.checkbox("Frostbite diffuse", o.sdfFrostbiteDiffuse);
    if (o.phase == "ggxFixed")
    {
        changed |= w.var("Roughness", o.sdfRoughness, 0.f, 1.f, .01f);
        changed |= w.var("Metallic", o.sdfMetallic, 0.f, 1.f, .01f);
    }
    bool fixedAlbedo = o.sdfFixedAlbedo.x >= 0.f;
    if (w.checkbox("Override albedo", fixedAlbedo))
    {
        o.sdfFixedAlbedo = float3(fixedAlbedo ? .5f : -1.f);
        changed = true;
    }
    if (fixedAlbedo) changed |= w.rgbColor("Fixed albedo", o.sdfFixedAlbedo);
    if (weave || joint) w.text("Lambert / Pure delta (fixed 4x4x4)");
    else if (mpField->tabulated())
    {
        static const Gui::DropdownList trackers = {{0, "Optical depth integral"}, {1, "Delta / ratio tracking"}, {2, "Pure delta (fixed 4x4x4)"}};
        uint32_t tracking = o.tracking == "fixed" ? 2u : uint32_t(o.tracking == "delta");
        changed |= w.dropdown("Tracking", trackers, tracking);
        o.tracking = tracking == 2 ? "fixed" : (tracking ? "delta" : "integral");
        w.tooltip("Pure delta uses fixed 4x4x4 extinction bounds and pointwise rejection on all rays including shadows. Requires positive amplitudes.");
    }
    else changed |= w.var("VDB integration steps per cell", o.vdbStepsPerCell, 1u, 128u);
    changed |= w.var("Max bounces", o.maxBounces, 0u, 128u);
    changed |= w.checkbox("Russian roulette", o.useRussianRoulette);
    if (o.useRussianRoulette) changed |= w.var("Start bounce", o.russianRouletteStartBounce, 1u, 128u);
    if (mpField->tabulated()) changed |= w.checkbox("Sparse octree", o.tabulatedOctree);
    if (mpField->tabulated() && o.tabulatedOctree)
    {
        static const Gui::DropdownList leaves = {{1, "1 x 1 x 1"}, {4, "4 x 4 x 4"}};
        changed |= w.dropdown("Minimum leaf", leaves, o.tabulatedOctreeLeafSize);
        const float maxBand = mpField->tabulated()->octreeBandLimit();
        changed |= w.var("Octree band (sigma)", o.tabulatedOctreeSigma, std::min(1.f, maxBand), maxBand, .5f);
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
    changed |= w.checkbox("Show primary normals and distance", o.sdfPrimaryNormals);
    if (!o.sdfPrimaryNormals)
    {
        changed |= w.checkbox("Show primary albedo", o.sdfPrimaryAlbedo);
        if (o.sdfPrimaryAlbedo) changed |= w.checkbox("Primary distance in alpha", o.sdfPrimaryDistance);
    }
    if (changed)
    {
        try { applyOptions(std::move(o), false); }
        catch (const std::exception& e) { mError = e.what(); }
    }
    if (!mError.empty()) w.text(mError);
}
