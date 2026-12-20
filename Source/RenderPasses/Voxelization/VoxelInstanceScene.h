#pragma once
#include "VoxelizationBase.h"
#include "OceanMesh.h"
#include "Core/API/RtAccelerationStructure.h"

struct VoxelGridAsset
{
    GridData grid{};
    std::vector<ref<Buffer>> materials, lobes, ellipsoids, masks, projectedAreas;
    std::vector<uint32_t> splitEnds, nodeCounts;
    ref<Buffer> octree, bricks;
    uint32_t nodeBase = 0; // First node in the shared buffer. Child indices stay local.
    uint32_t firstBrickNode = UINT32_MAX;
    uint32_t availableLODs = 0, formatVersion = 0;
    bool hasMasks = false;
    bool hasProjectedAreas = false;
    std::string lodMode, producer;
};

struct VoxelInstancePlacement
{
    uint32_t prototype;
    float4x4 worldFromLocal, localFromWorld;
};

struct VoxelSceneManifest
{
    struct Prototype
    {
        std::filesystem::path file;
        uint32_t maxLODLevel = UINT32_MAX; // Omitted means all baked levels. Zero selects leaves only.
    };
    std::vector<Prototype> prototypes;
    std::vector<VoxelInstancePlacement> instances;
    std::filesystem::path oceanDirectory;
    float oceanIor = 1.1f;
    std::vector<CoastSurface> coastSurfaces;

    static VoxelSceneManifest read(const std::filesystem::path& path);
};

// Instances refer to shared prototype resources. DXR intersects each prototype's
// local grid bounds and the shader tests the contained ellipsoids.
struct VoxelInstanceScene
{
    std::vector<ref<Buffer>> octrees, bricks;
    std::vector<ref<RtAccelerationStructure>> bottomLevels;
    ref<RtAccelerationStructure> topLevel;
    ref<Buffer> prototypeBuffer, instanceBuffer;
    uint32_t prototypeCount = 0, instanceCount = 0;
    bool hasBricks = false;
    bool hasSharedOctree() const { return octrees.size() == 1; }

    VoxelInstanceScene(ref<Device> device, RenderContext* context, const std::vector<VoxelGridAsset>& assets,
                       const VoxelSceneManifest& manifest);
    void bind(const ShaderVar& root) const;
};
