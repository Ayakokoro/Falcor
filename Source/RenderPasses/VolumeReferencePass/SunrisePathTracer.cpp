#include "SunrisePathTracer.h"
#include "../LatticeGPIS/UnifiedGPISField.h"
#include "Core/AssetResolver.h"
#include <cmath>

SunrisePathTracer::SunrisePathTracer(ref<Device> device, const Properties& props) : RenderPass(device), mProperties(props)
{
    auto resolve = [&](const char* name) {
        auto path = AssetResolver::getDefaultResolver().resolvePath(props.get<std::filesystem::path>(name));
        FALCOR_CHECK(!path.empty(), "SunrisePathTracer requires an existing {}.", name);
        return path;
    };
    auto mesh = std::make_shared<MeshDistanceField>(resolve("meshFile"));
    FALCOR_CHECK(mesh->hasTexCoords() && !mesh->getBaseColorTexturePath().empty(), "Expected a UV mapped terrain with a diffuse texture.");
    mMesh = mesh->createSurfaceUVBuffers(device);
    mpAlbedo = Texture::createFromFile(device, mesh->getBaseColorTexturePath(), true, true);
    FALCOR_CHECK(mpAlbedo, "Failed to load the terrain texture.");
    mpSampler = device->createSampler(Sampler::Desc());
    // useClipmap=false uploads the actual VDB nodes, including the zero border.
    const auto densityFile = resolve("cloudDensityFile");
    const auto densityGrid = props.get<std::string>("cloudDensityGrid", "density");
    mpNativeDensity = std::make_unique<DensityClipmap>(device, densityFile, densityGrid, 65, 1, false);
    const float extinction = props.get<float>("cloudExtinctionScale");
    const float3 albedo = props.get<float3>("cloudColor");
    const float3 sun = props.get<float3>("sdfSunDirection");
    const float3 irradiance = props.get<float3>("sdfSunIrradiance");
    const float skyScale = props.get<float>("sdfSunSkyScale");
    FALCOR_CHECK(extinction >= 0.f && std::isfinite(extinction * mpNativeDensity->getMaxDensity()) &&
                 all(albedo >= 0.f) && all(albedo <= 1.f) && length(sun) > 0.f && std::isfinite(length(sun)) &&
                 all(isfinite(irradiance)) && all(irradiance >= 0.f) && std::isfinite(skyScale) && skyScale >= 0.f,
                 "Invalid cloud or lighting parameters.");

    // Match the GPIS camera haze length, which uses the diagonal of its padded world cube.
    const uint32_t resolution = props.get<uint32_t>("clipmapResolution");
    const float amplitude = props.get<float>("amplitude");
    FALCOR_CHECK(resolution > 7 && amplitude >= 0.f && std::isfinite(amplitude), "Invalid haze bounds.");
    AABB bounds = mesh->getBounds();
    bounds.minPoint -= float3(6.f * amplitude);
    bounds.maxPoint += float3(6.f * amplitude);
    bounds.include(mpNativeDensity->getBounds().minPoint).include(mpNativeDensity->getBounds().maxPoint);
    const auto size = bounds.extent();
    float spacing = std::max({size.x, size.y, size.z}) / float(resolution - 7);
    mFogDistance = length(float3(spacing * float(resolution - 1)));

    if (props.get<bool>("cloudDensityClipmap", false))
    {
        // Duplicate the GPIS world grid and raw density samples. Keep exact
        // triangle intersections, so we only need the mesh for grid bounds.
        UnifiedGPISParameters params;
        params.densityFirst = true;
        params.surfaceEnabled = false;
        params.surfaceAmplitude = amplitude;
        params.cloudAmplitude = props.get<float>("cloudAmplitude", .085f);
        params.cloudLength = props.get<float>("cloudCorrelationLength", .052f);
        params.extinctionScale = extinction;
        mpCloudDensityClipmap = UnifiedGPISField::create(device, mesh, densityFile, densityGrid, resolution,
                                                        props.get<uint32_t>("clipmapLevels"), params);
    }
}

RenderPassReflection SunrisePathTracer::reflect(const CompileData&)
{
    RenderPassReflection r;
    r.addOutput("color", "Linear mesh and volume path radiance").texture2D().format(ResourceFormat::RGBA32Float)
        .bindFlags(ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    return r;
}

void SunrisePathTracer::execute(RenderContext* context, const RenderData& data)
{
    FALCOR_CHECK(mpScene, "SunrisePathTracer needs a scene camera.");
    if (!mpTrace)
    {
        DefineList defines;
        if (mpCloudDensityClipmap)
        {
            defines.add("GPIS_MESH_CLIPMAP", "1");
            defines.add("GPIS_UNIFIED_FIELD", "1");
        }
        mpTrace = ComputePass::create(mpDevice, "RenderPasses/VolumeReferencePass/SunrisePathTracer.cs.slang", "main", defines);
    }
    const auto& camera = mpScene->getCamera()->getData();
    if (mpCloudDensityClipmap) mpCloudDensityClipmap->update(context, camera.posW, 0., 0.f);
    const auto output = data.getTexture("color");
    const uint2 dims(output->getWidth(), output->getHeight());
    auto root = mpTrace->getRootVar();
    auto cb = root["CB"];
    cb["gCameraPosition"] = camera.posW;
    cb["gCameraU"] = camera.cameraU;
    cb["gCameraV"] = camera.cameraV;
    cb["gCameraW"] = camera.cameraW;
    cb["gFrameDim"] = dims;
    cb["gSeed"] = mProperties.get<uint32_t>("seed") + mFrameIndex++;
    cb["gSunDirection"] = normalize(mProperties.get<float3>("sdfSunDirection"));
    cb["gSunIrradiance"] = mProperties.get<float3>("sdfSunIrradiance");
    cb["gSunSkyScale"] = mProperties.get<float>("sdfSunSkyScale");
    cb["gCloudColor"] = mProperties.get<float3>("cloudColor");
    cb["gExtinction"] = mProperties.get<float>("cloudExtinctionScale");
    cb["gFogDistance"] = mFogDistance;
    cb["gRouletteStart"] = mProperties.get<uint32_t>("russianRouletteStartBounce");
    cb["gCloudOpacityOnly"] = uint32_t(mProperties.get<bool>("cloudOpacityOnly", false));
    mMesh.bind(root);
    mpNativeDensity->bind(root["gDensity"]);
    if (mpCloudDensityClipmap) mpCloudDensityClipmap->bind(root["gField"]);
    root["gMeshBaseColor"] = mpAlbedo;
    root["gMeshSampler"] = mpSampler;
    root["gOutput"] = output;
    mpTrace->execute(context, uint3(dims, 1));
}
