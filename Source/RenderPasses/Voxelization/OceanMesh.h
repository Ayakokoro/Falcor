#pragma once

#include "Core/API/RtAccelerationStructure.h"
#include "Core/Program/ShaderVar.h"
#include <filesystem>

// The two osOcean PLYs share a single world-space triangle index range.
struct OceanMesh
{
    OceanMesh(Falcor::ref<Falcor::Device> device, Falcor::RenderContext* context, const std::filesystem::path& oceanDirectory);
    void bind(const Falcor::ShaderVar& root) const;

    Falcor::ref<Falcor::RtAccelerationStructure> tlas;
    Falcor::ref<Falcor::Buffer> vertices, indices;
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;

private:
    Falcor::ref<Falcor::RtAccelerationStructure> mBlas;
};
