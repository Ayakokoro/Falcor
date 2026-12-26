#include "VoxelInstanceScene.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>

namespace
{
struct GpuPrototype
{
    float4 originAndPitch;
    uint4 shapeAndDepth;
    uint4 resources;
};

struct GpuInstance
{
    float4 worldFromLocal[3];
    float4 localFromWorld[3];
    uint4 metadata;
};
static_assert(sizeof(GpuPrototype) == 48 && sizeof(GpuInstance) == 112);

ref<RtAccelerationStructure> buildStructure(ref<Device> device, RenderContext* context,
                                           const RtAccelerationStructureBuildInputs& inputs,
                                           std::vector<ref<Buffer>>& scratchBuffers)
{
    const auto info = RtAccelerationStructure::getPrebuildInfo(device.get(), inputs);
    auto storage = device->createBuffer(info.resultDataMaxSize, ResourceBindFlags::AccelerationStructure, MemoryType::DeviceLocal);
    auto scratch = device->createBuffer(info.scratchDataSize, ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal);
    RtAccelerationStructure::Desc desc;
    desc.setKind(inputs.kind).setBuffer(storage, 0, info.resultDataMaxSize);
    auto result = RtAccelerationStructure::create(device, desc);
    RtAccelerationStructure::BuildDesc build{};
    build.inputs = inputs;
    build.dest = result.get();
    build.scratchData = scratch->getGpuAddress();
    context->buildAccelerationStructure(build, 0, nullptr);
    context->uavBarrier(storage.get());
    scratchBuffers.push_back(scratch);
    return result;
}
}

VoxelSceneManifest VoxelSceneManifest::read(const std::filesystem::path& path)
{
    std::ifstream stream(path);
    FALCOR_CHECK(stream, "Cannot open voxel scene: {}", path.string());
    auto json = nlohmann::json::parse(stream);
    const auto& prototypes = json.at("prototypes");
    const auto& instances = json.at("instances");
    FALCOR_CHECK(prototypes.is_array() && !prototypes.empty() && prototypes.size() <= UINT32_MAX, "Invalid prototype list in {}", path.string());
    FALCOR_CHECK(instances.is_array() && !instances.empty() && instances.size() <= (1u << 24), "Invalid DXR instance count in {}", path.string());
    VoxelSceneManifest manifest;
    if (json.contains("ocean"))
    {
        const auto& ocean = json.at("ocean");
        auto directory = std::filesystem::u8path(ocean.at("directory").get<std::string>());
        FALCOR_CHECK(!directory.empty(), "Empty ocean mesh directory in {}", path.string());
        manifest.oceanDirectory = (path.parent_path() / directory).lexically_normal();
        manifest.oceanIor = ocean.value("eta", 1.1f);
        FALCOR_CHECK(std::isfinite(manifest.oceanIor) && manifest.oceanIor > 1.f && manifest.oceanIor <= 3.f,
                     "Ocean eta must be in (1, 3].");
    }
    if (json.contains("coast"))
    {
        const auto& entries = json.at("coast");
        FALCOR_CHECK(entries.is_object() || entries.is_array(), "Expected a coast object or list in {}", path.string());
        auto addSurface = [&](const nlohmann::json& coast)
        {
            FALCOR_CHECK(!manifest.oceanDirectory.empty(), "The coast shares the ocean triangle scene. Specify ocean.directory.");
            FALCOR_CHECK(coast.is_object(), "Expected a surface object in {}", path.string());
            auto file = std::filesystem::u8path(coast.at("file").get<std::string>());
            FALCOR_CHECK(!file.empty(), "Empty coast mesh filename in {}", path.string());
            CoastSurface surface;
            surface.file = (path.parent_path() / file).lexically_normal();
            if (coast.contains("quadColors"))
            {
                auto colors = std::filesystem::u8path(coast.at("quadColors").get<std::string>());
                FALCOR_CHECK(!colors.empty(), "Empty ground quad color filename in {}", path.string());
                surface.quadColors = (path.parent_path() / colors).lexically_normal();
            }
            if (coast.contains("albedo"))
            {
                const auto& color = coast.at("albedo");
                FALCOR_CHECK(color.is_array() && color.size() == 3, "Expected RGB coast albedo in {}", path.string());
                for (uint32_t i = 0; i < 3; ++i)
                {
                    float value = color.at(i).get<float>();
                    FALCOR_CHECK(std::isfinite(value) && value >= 0.f && value <= 1.f, "Invalid coast reflectance in {}", path.string());
                    surface.albedo[i] = value;
                }
            }
            manifest.coastSurfaces.push_back(std::move(surface));
        };
        if (entries.is_object()) addSurface(entries);
        else for (const auto& entry : entries) addSurface(entry);
    }
    for (const auto& prototype : prototypes)
    {
        auto file = std::filesystem::u8path(prototype.at("file").get<std::string>());
        FALCOR_CHECK(!file.empty(), "Empty voxel prototype filename in {}", path.string());
        FALCOR_CHECK(manifest.oceanDirectory.empty() || file.filename() != "osOcean.bin",
                     "Exclude osOcean.bin when using the ocean triangle mesh.");
        for (const auto& surface : manifest.coastSurfaces)
        {
            // Only exclude the mixed grid belonging to this particular ground mesh.
            const auto mesh = surface.file.filename().string();
            const auto grid = file.filename().string();
            const bool duplicate =
                (grid == "isCoastline.bin" && mesh.find("isCoastline_geometry_") == 0) ||
                (grid == "isMountainA.bin" && mesh.find("isMountainA_geometry_") == 0) ||
                (grid == "isDunesB.bin" && (mesh == "dunes-terrain.ply" || mesh.find("isDunesB_geometry_") == 0));
            FALCOR_CHECK(!duplicate, "Use the vegetation-only grid instead of {} with ground mesh {}.", grid, mesh);
        }
        Prototype desc{(path.parent_path() / file).lexically_normal()};
        if (prototype.contains("maxLODLevel"))
        {
            const auto& limit = prototype.at("maxLODLevel");
            FALCOR_CHECK(limit.is_number_unsigned() && limit.get<uint64_t>() <= UINT32_MAX,
                         "Invalid maxLODLevel for {} in {}. Expected a nonnegative 32-bit integer.", file.string(), path.string());
            desc.maxLODLevel = limit.get<uint32_t>();
        }
        manifest.prototypes.push_back(std::move(desc));
    }
    for (const auto& entry : instances)
    {
        VoxelInstancePlacement p{};
        const auto& index = entry.at("prototype");
        FALCOR_CHECK(index.is_number_unsigned() && index.get<uint64_t>() < manifest.prototypes.size(), "Invalid voxel prototype index in {}", path.string());
        p.prototype = index.get<uint32_t>();
        if (entry.contains("transform"))
        {
            const auto& m = entry.at("transform");
            FALCOR_CHECK(m.is_array() && m.size() == 16, "Expected 16 glTF column-major transform components in {}", path.string());
            for (uint32_t row = 0; row < 4; ++row)
                for (uint32_t col = 0; col < 4; ++col)
                {
                    float value = m.at(4 * col + row).get<float>();
                    FALCOR_CHECK(std::isfinite(value), "Non-finite transform in {}", path.string());
                    p.worldFromLocal[row][col] = value;
                }
        }
        FALCOR_CHECK(all(p.worldFromLocal[3] == float4(0, 0, 0, 1)), "Voxel instance transform must be affine in {}", path.string());
        float determinant = math::determinant(float3x3(p.worldFromLocal));
        FALCOR_CHECK(determinant != 0.f && std::isfinite(determinant), "Singular voxel instance transform in {}", path.string());
        p.localFromWorld = math::inverse(p.worldFromLocal);
        for (uint32_t row = 0; row < 3; ++row)
            for (uint32_t col = 0; col < 4; ++col)
                FALCOR_CHECK(std::isfinite(p.localFromWorld[row][col]), "Non-finite inverse voxel transform in {}", path.string());
        manifest.instances.push_back(p);
    }
    return manifest;
}

VoxelInstanceScene::VoxelInstanceScene(ref<Device> device, RenderContext* context, const std::vector<VoxelGridAsset>& assets,
                                       const VoxelSceneManifest& manifest)
{
    FALCOR_CHECK(device->isFeatureSupported(Device::SupportedFeatures::RaytracingTier1_1),
                 "Voxel instances require inline ray queries (ray tracing tier 1.1).");
    std::vector<GpuPrototype> prototypes;
    std::vector<uint4> metadata;
    std::vector<RtAABB> bounds;
    uint32_t payloadBase = 0, firstBuffer = 0;
    FALCOR_CHECK(assets.size() == manifest.prototypes.size(), "Voxel asset count does not match the scene manifest.");
    prototypeCount = uint32_t(assets.size());
    for (size_t i = 0; i < assets.size(); ++i)
    {
        const auto& asset = assets[i];
        const auto& g = asset.grid;
        FALCOR_CHECK(all(g.voxelCount > uint3(0)) && g.voxelSize.x > 0 && std::isfinite(g.voxelSize.x)
                     && all(g.voxelSize == float3(g.voxelSize.x)), "Voxel prototypes must have positive, cubic cells.");
        RtAABB box{g.gridMin, g.gridMin + float3(g.voxelCount) * g.voxelSize};
        for (uint32_t axis = 0; axis < 3; ++axis)
            FALCOR_CHECK(std::isfinite(box.min[axis]) && std::isfinite(box.max[axis]) && box.min[axis] < box.max[axis],
                         "Voxel prototype has invalid local-space bounds.");
        FALCOR_CHECK(asset.splitEnds.back() <= UINT32_MAX - payloadBase, "Too many voxel scene payloads.");
        // Both primary traversal and inherited ray LODs consult resources.y.
        // Keep the baked level count and payload offsets intact on the host.
        const uint32_t maxLod = std::min(asset.availableLODs, manifest.prototypes[i].maxLODLevel);
        prototypes.push_back({float4(g.gridMin, g.voxelSize.x), uint4(g.voxelCount, uint32_t(asset.nodeCounts.size() - 1)),
                              uint4(payloadBase, maxLod, asset.hasMasks ? 1u : 0u, asset.firstBrickNode)});
        // Reuse the unused instance lanes for the first payload split and local tree base.
        metadata.emplace_back(uint32_t(i), firstBuffer, asset.splitEnds.front(), asset.nodeBase);
        firstBuffer += uint32_t(asset.splitEnds.size());
        payloadBase += asset.splitEnds.back();
        bounds.push_back(box);
        if (asset.nodeBase == 0) octrees.push_back(asset.octree);
        bricks.push_back(asset.bricks);
        hasBricks |= bool(asset.bricks);
    }
    if (hasBricks)
    {
        const uint3 emptyBrick{};
        auto dummy = device->createStructuredBuffer(sizeof(emptyBrick), 1, ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, &emptyBrick);
        for (auto& brick : bricks) if (!brick) brick = dummy;
    }
    prototypeBuffer = device->createStructuredBuffer(sizeof(GpuPrototype), uint32_t(prototypes.size()), ResourceBindFlags::ShaderResource,
                                                      MemoryType::DeviceLocal, prototypes.data());
    auto aabbs = device->createStructuredBuffer(sizeof(RtAABB), uint32_t(bounds.size()), ResourceBindFlags::ShaderResource,
                                                MemoryType::DeviceLocal, bounds.data());
    context->resourceBarrier(aabbs.get(), Resource::State::NonPixelShader);
    std::vector<ref<Buffer>> scratchBuffers;
    for (size_t i = 0; i < assets.size(); ++i)
    {
        RtGeometryDesc geometry{};
        geometry.type = RtGeometryType::ProcedurePrimitives;
        geometry.content.proceduralAABBs = {1, aabbs->getGpuAddress() + i * sizeof(RtAABB), sizeof(RtAABB)};
        RtAccelerationStructureBuildInputs in{};
        in.kind = RtAccelerationStructureKind::BottomLevel;
        in.flags = RtAccelerationStructureBuildFlags::PreferFastTrace;
        in.geometryDescs = &geometry;
        in.descCount = 1;
        bottomLevels.push_back(buildStructure(device, context, in, scratchBuffers));
    }
    std::vector<RtInstanceDesc> descriptions;
    std::vector<GpuInstance> gpuInstances;
    for (const auto& placement : manifest.instances)
    {
        RtInstanceDesc d{};
        // DXR and Falcor both use three row-major float4 rows for this descriptor.
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 4; ++col)
                d.transform[row][col] = placement.worldFromLocal[row][col];
        d.instanceID = uint32_t(descriptions.size());
        d.instanceMask = 0xff;
        d.accelerationStructure = bottomLevels[placement.prototype]->getGpuAddress();
        descriptions.push_back(d);
        GpuInstance instance{};
        for (int row = 0; row < 3; ++row)
        {
            instance.worldFromLocal[row] = placement.worldFromLocal[row];
            instance.localFromWorld[row] = placement.localFromWorld[row];
        }
        instance.metadata = metadata[placement.prototype];
        gpuInstances.push_back(instance);
    }
    instanceCount = uint32_t(descriptions.size());
    instanceBuffer = device->createStructuredBuffer(sizeof(GpuInstance), instanceCount, ResourceBindFlags::ShaderResource,
                                                     MemoryType::DeviceLocal, gpuInstances.data());
    auto rtInstances = device->createBuffer(sizeof(RtInstanceDesc) * descriptions.size(), ResourceBindFlags::ShaderResource,
                                             MemoryType::DeviceLocal, descriptions.data());
    context->resourceBarrier(rtInstances.get(), Resource::State::NonPixelShader);
    RtAccelerationStructureBuildInputs in{};
    in.kind = RtAccelerationStructureKind::TopLevel;
    in.flags = RtAccelerationStructureBuildFlags::PreferFastTrace;
    in.descCount = instanceCount;
    in.instanceDescs = rtInstances->getGpuAddress();
    topLevel = buildStructure(device, context, in, scratchBuffers);
    context->submit(true);
}

void VoxelInstanceScene::bind(const ShaderVar& root) const
{
    root["voxelSceneAS"].setAccelerationStructure(topLevel);
    root["voxelPrototypes"] = prototypeBuffer;
    root["voxelInstances"] = instanceBuffer;
    for (size_t i = 0; i < octrees.size(); ++i)
        root["prototypeOctrees"][i] = octrees[i];
    if (hasBricks)
        for (size_t i = 0; i < bricks.size(); ++i) root["prototypeBricks"][i] = bricks[i];
}
