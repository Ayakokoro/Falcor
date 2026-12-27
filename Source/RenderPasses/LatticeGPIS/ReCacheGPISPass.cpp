#include "ReCacheGPISPass.h"
#include "Core/AssetResolver.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include "Scene/Lights/EnvMap.h"
#include "Utils/Timing/Profiler.h"

ReCacheGPISPass::ReCacheGPISPass(ref<Device> device, const Properties& props) : RenderPass(device)
{
    Sampler::Desc d;
    d.setFilterMode(TextureFilteringMode::Linear, TextureFilteringMode::Linear, TextureFilteringMode::Point);
    d.setAddressingMode(TextureAddressingMode::Clamp, TextureAddressingMode::Clamp, TextureAddressingMode::Clamp);
    mpLinear = device->createSampler(d);
    setProperties(props);
}

void ReCacheGPISPass::invalidateLayout()
{
    mpLayout.reset();
    mpCorners.reset();
    mpActiveTiles.reset();
    mpActiveVoxels.reset();
    // Release any stale buffer views held by the compute variables too.
    mpGenerate.reset();
    mpFlags.reset();
    mpTrace.reset();
    mReset = true;
}

void ReCacheGPISPass::setProperties(const Properties& props)
{
    Options o = mOptions;
    auto known = getProperties();
    for (const auto& [key, value] : props)
        FALCOR_CHECK(known.has(key), "Unknown ReCacheGPISPass property '{}'.", key);
    auto read = [&](std::string_view key, auto& value) { props.getTo(key, value); };
    o.serialize(read);
    FALCOR_CHECK(o.kappa >= .25f && std::isfinite(o.kappa) && o.band > 0.f && std::isfinite(o.band),
                 "ReCache requires finite kappa >= 0.25 and finite positive band.");
    FALCOR_CHECK(std::isfinite(o.marchStepInEll) && o.marchStepInEll > 0.f, "Expected positive finite March3D step in min ell.");
    FALCOR_CHECK(o.sdfBSDF == "ggx" || o.sdfBSDF == "conductor" || o.sdfBSDF == "lambert",
                 "Expected ReCache sdfBSDF to be ggx, conductor or lambert.");
    FALCOR_CHECK(o.quadSize >= 0.f && std::isfinite(o.quadSize) && all(isfinite(o.quadCenter)) &&
                 all(isfinite(o.quadPower)) && all(o.quadPower >= 0.f) && !(o.quadSize > 0.f && o.sdfSunEnabled),
                 "Supply one directional key or one downward-facing square emitter with finite nonnegative power.");
    FALCOR_CHECK(o.maxScatters >= 1 && o.maxScatters <= 128, "Expected 1 to 128 scattering events.");
    FALCOR_CHECK(std::isfinite(length(o.sdfSunDirection)) && length(o.sdfSunDirection) > 1.e-6f &&
                 all(isfinite(o.sdfSunIrradiance)) && all(o.sdfSunIrradiance >= 0.f) &&
                 std::isfinite(o.sdfSunSkyScale) && o.sdfSunSkyScale >= 0.f, "Invalid ReCache lighting settings.");
    FALCOR_CHECK(o.sdfGroundHalfExtent > 0.f && std::isfinite(o.sdfGroundHalfExtent) &&
                 all(o.sdfGroundAlbedo >= 0.f) && all(o.sdfGroundAlbedo <= 1.f), "Invalid ReCache ground settings.");
    if (!mpField || props.has("sdfFile"))
    {
        FALCOR_CHECK(hasExtension(o.sdfFile, "gpis"), "ReCacheGPISPass requires a tabulated .gpis file.");
        auto path = AssetResolver::getDefaultResolver().resolvePath(o.sdfFile);
        FALCOR_CHECK(!path.empty(), "Cannot find GPIS file '{}'.", o.sdfFile);
        auto field = std::make_unique<TabulatedGPIS>(mpDevice, path);
        FALCOR_CHECK(!field->hasJointGrid() && !field->hasWeave(), "ReCache requires scalar mean, amplitude and length grids.");
        invalidateLayout();
        mpField = std::move(field);
    }
    else if (o.march3D != mOptions.march3D || o.kappa != mOptions.kappa || o.band != mOptions.band)
        invalidateLayout();
    if (o.sdfBSDF != mOptions.sdfBSDF || (o.quadSize > 0.f) != (mOptions.quadSize > 0.f) ||
        o.voxelSlope != mOptions.voxelSlope || o.importanceSampleEnv != mOptions.importanceSampleEnv) mpTrace.reset();
    mOptions = std::move(o);
    mReset = true;
}

RenderPassReflection ReCacheGPISPass::reflect(const CompileData&)
{
    RenderPassReflection r;
    r.addOutput("color", "One linear HDR sample of a Global GPIS").texture2D()
        .format(ResourceFormat::RGBA32Float).bindFlags(ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
    return r;
}

void ReCacheGPISPass::prepare(RenderContext* context)
{
    if (!mOptions.march3D && !mpLayout)
    {
        auto layout = std::make_unique<ReCacheLayout>(mpDevice, context, *mpField, mOptions.kappa, mOptions.band);
        mpCorners = mpDevice->createStructuredBuffer(16, std::max(1u, layout->cornerCount));
        mpActiveTiles = mpDevice->createStructuredBuffer(4, std::max(1u, layout->tileCount));
        mpActiveVoxels = mpDevice->createStructuredBuffer(4, std::max(1u, layout->voxelCount));
        mpGenerate = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/ReCacheCorners.cs.slang", "main");
        mpFlags = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/ReCacheFlags.cs.slang", "main");
        mpLayout = std::move(layout);
        mReset = true;
    }
    bool env = mOptions.sdfUseSceneEnvMap && mpScene->getEnvMap();
    if (env && mOptions.importanceSampleEnv)
    {
        if (!mpEnvironment || mpEnvironment->getEnvMap() != mpScene->getEnvMap())
        {
            mpEnvironment = std::make_unique<EnvMapSampler>(mpDevice, mpScene->getEnvMap());
            mReset = true;
        }
    }
    else mpEnvironment.reset();
    if (!mpTrace || mEnv != env)
    {
        DefineList defines;
        if (env) defines.add("RC_ENV", "1");
        if (mpEnvironment) defines.add("RC_ENV_IMPORTANCE", "1");
        if (mOptions.sdfBSDF == "conductor") defines.add("RC_CONDUCTOR", "1");
        if (mOptions.sdfBSDF == "lambert") defines.add("RC_LAMBERT", "1");
        if (mOptions.quadSize > 0.f) defines.add("RC_QUAD", "1");
        if (mOptions.march3D) defines.add("RC_MARCH3D", "1");
        else if (mOptions.voxelSlope) defines.add("RC_VOXEL_SLOPE", "1");
        defines.add("RC_OBJECTS", std::to_string(mpField->objectCount()));
        mpTrace = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/ReCacheTrace.cs.slang", "main", defines);
        mEnv = env;
        mReset = true;
    }
}

void ReCacheGPISPass::execute(RenderContext* context, const RenderData& data)
{
    auto output = data.getTexture("color");
    if (!mpScene || !mpScene->getCamera())
    {
        context->clearUAV(output->getUAV().get(), float4(0.f));
        return;
    }
    prepare(context);
    if (mReset)
    {
        auto& dict = data.getDictionary();
        auto flags = dict.getValue(kRenderPassRefreshFlags, RenderPassRefreshFlags::None);
        dict[kRenderPassRefreshFlags] = flags | RenderPassRefreshFlags::RenderOptionsChanged;
        mFrame = 0;
        mReset = false;
    }
    const auto& o = mOptions;
    if (mpLayout && mpLayout->chunkCount > 0 && (!o.freezeRealization || mFrame == 0))
    {
        const auto& l = *mpLayout;
        uint32_t row = std::min(65535u, l.chunkCount);
        uint3 dispatch(row * 256u, (l.chunkCount + row - 1) / row, 1u);
        auto bindWork = [&](const ShaderVar& r)
        {
            r["gTiles"] = l.tiles;
            r["gChunks"] = l.chunks;
            r["gCorners"] = mpCorners;
            r["gChunkCount"] = l.chunkCount;
            r["gRowWidth"] = row;
        };
        {
            FALCOR_PROFILE(context, "ReCacheCorners");
            auto r = mpGenerate->getRootVar();
            bindWork(r);
            mpField->bind(r["gField"]);
            r["gLinear"] = mpLinear;
            r["gWidths"] = l.widths;
            r["gSeed"] = o.seed + mFrame;
            mpGenerate->execute(context, dispatch);
        }
        if (o.skipEmpty)
        {
            FALCOR_PROFILE(context, "ReCacheFlags");
            context->clearUAV(mpActiveTiles->getUAV().get(), uint4(0));
            auto r = mpFlags->getRootVar();
            bindWork(r);
            r["gIntervals"] = l.intervals;
            r["gActiveTiles"] = mpActiveTiles;
            r["gActiveVoxels"] = mpActiveVoxels;
            mpFlags->execute(context, dispatch);
        }
    }
    {
        FALCOR_PROFILE(context, "ReCacheTrace");
        const auto& camera = mpScene->getCamera()->getData();
        uint2 dims(output->getWidth(), output->getHeight());
        auto r = mpTrace->getRootVar();
        mpField->bind(r["gField"]);
        if (mEnv) mpScene->getEnvMap()->bindShaderData(r["gSceneEnvMap"]);
        if (mpEnvironment) mpEnvironment->bindShaderData(r["gImportance"]);
        r["gOutput"] = output;
        r["gLinear"] = mpLinear;
        auto cb = r["CB"];
        if (o.march3D)
        {
            cb["realizationSeed"] = o.seed + (o.freezeRealization ? 0u : mFrame);
            cb["marchShared"] = uint32_t(o.marchShared);
            cb["marchStepInEll"] = o.marchStepInEll;
        }
        else
        {
            const auto& l = *mpLayout;
            r["gTiles"] = l.tiles;
            r["gTileMap"] = l.tileMap;
            r["gActiveTiles"] = mpActiveTiles;
            r["gActiveVoxels"] = mpActiveVoxels;
            r["gCorners"] = mpCorners;
            if (o.voxelSlope) r["gIntervals"] = l.intervals;
            cb["dims"][0] = l.dims[0];
            cb["dims"][1] = l.dims[1];
            cb["widths"] = l.widths;
            cb["skipEmpty"] = uint32_t(o.skipEmpty);
        }
        cb["frameDim"] = dims;
        cb["cameraPosition"] = camera.posW;
        cb["cameraU"] = camera.cameraU;
        cb["cameraV"] = camera.cameraV;
        cb["cameraW"] = camera.cameraW;
        cb["frameSeed"] = o.seed + mFrame;
        cb["maxScatters"] = o.maxScatters;
        cb["primary"] = uint32_t(o.sdfPrimaryAlbedo || o.sdfPrimaryNormals);
        cb["distance"] = uint32_t(o.sdfPrimaryDistance || o.sdfPrimaryNormals);
        cb["normals"] = uint32_t(o.sdfPrimaryNormals);
        cb["sun"] = normalize(o.sdfSunDirection);
        cb["irradiance"] = o.sdfSunEnabled ? o.sdfSunIrradiance : float3(0.f);
        cb["sky"] = o.sdfSkyLighting ? o.sdfSunSkyScale : 0.f;
        cb["ground"] = o.sdfGroundAlbedo;
        cb["extent"] = o.sdfGroundEnabled ? o.sdfGroundHalfExtent : 0.f;
        cb["useMIS"] = uint32_t(o.useMIS);
        if (o.quadSize > 0.f)
        {
            cb["quad"] = float4(o.quadCenter, o.quadSize);
            cb["quadLe"] = o.quadPower / (3.14159265f * o.quadSize * o.quadSize);
        }
        mpTrace->execute(context, uint3(dims, 1));
    }
    ++mFrame;
}

void ReCacheGPISPass::renderUI(Gui::Widgets& w)
{
    auto o = mOptions;
    if (mpLayout)
        w.text(fmt::format("{} tiles, {} noise corners, {} voxels", mpLayout->tileCount, mpLayout->cornerCount, mpLayout->voxelCount));
    bool changed = w.checkbox("Freeze realization", o.freezeRealization);

    changed |= w.checkbox("Environment MIS", o.useMIS);
    changed |= w.checkbox("Importance sample HDR environment", o.importanceSampleEnv);
    changed |= w.var("Scattering events", o.maxScatters, 1u, 128u);
    if (o.march3D)
    {
        changed |= w.checkbox("Share direct realization across paths", o.marchShared);
        changed |= w.var("March step / min ell", o.marchStepInEll, .001f, 1.f, .01f);
    }
    else
    {
        changed |= w.checkbox("Skip empty tiles and voxels", o.skipEmpty);
        changed |= w.checkbox("Per-voxel mean gradient bounds", o.voxelSlope);
        changed |= w.var("Voxels per correlation length", o.kappa, .25f, 4.f, .25f);
        changed |= w.var("Band in standard deviations", o.band, 1.f, 8.f, .25f);
    }
    if (changed)
    {
        if (o.kappa != mOptions.kappa || o.band != mOptions.band) invalidateLayout();
        if (o.voxelSlope != mOptions.voxelSlope || o.importanceSampleEnv != mOptions.importanceSampleEnv) mpTrace.reset();
        mOptions = o;
        mReset = true;
    }
}
