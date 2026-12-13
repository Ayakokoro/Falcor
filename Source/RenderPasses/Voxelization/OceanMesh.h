#pragma once

#include "Core/API/RtAccelerationStructure.h"
#include "Core/Program/ShaderVar.h"
#include <filesystem>

// The two osOcean PLYs come first, followed by an optional opaque sand mesh.
// Both BLASes reference global vertices in the same world-space buffers.
struct OceanMesh
{
    OceanMesh(
        Falcor::ref<Falcor::Device> device,
        Falcor::RenderContext* context,
        const std::filesystem::path& oceanDirectory,
        const std::filesystem::path& coastFile = {}
    );
    void bind(const Falcor::ShaderVar& root) const;

    Falcor::ref<Falcor::RtAccelerationStructure> tlas;
    Falcor::ref<Falcor::Buffer> vertices, indices;
    uint32_t vertexCount = 0;   // Ocean vertices only.
    uint32_t triangleCount = 0; // Ocean triangles, also the coast's first global triangle.
    uint32_t coastTriangleCount = 0;

private:
    Falcor::ref<Falcor::RtAccelerationStructure> mBlas, mCoastBlas;
};
