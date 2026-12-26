#pragma once

#include "Core/API/RtAccelerationStructure.h"
#include "Core/Program/ShaderVar.h"
#include "Utils/Math/VectorTypes.h"
#include <filesystem>
#include <vector>

struct CoastSurface
{
    std::filesystem::path file;
    Falcor::float3 albedo = Falcor::float3(0.59f, 0.59f, 0.61f);
    // Optional linear RGB tiles for successive PLY quad pairs.
    std::filesystem::path quadColors;
};

// The two osOcean PLYs come first, followed by the opaque ground surfaces.
// Both BLASes reference global vertices in the same world-space buffers.
struct OceanMesh
{
    OceanMesh(
        Falcor::ref<Falcor::Device> device,
        Falcor::RenderContext* context,
        const std::filesystem::path& oceanDirectory,
        const std::vector<CoastSurface>& surfaces = {},
        bool stitchOuterTile = false
    );
    void bind(const Falcor::ShaderVar& root) const;

    Falcor::ref<Falcor::RtAccelerationStructure> tlas;
    Falcor::ref<Falcor::Buffer> vertices, indices;
    uint32_t vertexCount = 0;   // Ocean vertices only.
    uint32_t triangleCount = 0; // Ocean triangles, also the coast's first global triangle.
    uint32_t coastTriangleCount = 0;
    const std::filesystem::path directory;
    const std::vector<CoastSurface> coastSurfaces;
    const bool stitched;

private:
    Falcor::ref<Falcor::RtAccelerationStructure> mBlas, mCoastBlas;
    Falcor::ref<Falcor::Buffer> mCoastMaterials, mCoastColors;
};
