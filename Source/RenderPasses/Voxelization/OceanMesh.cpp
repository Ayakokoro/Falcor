#include "OceanMesh.h"
#include "Core/API/Device.h"
#include "Core/API/RenderContext.h"
#include "Utils/Logger.h"
#include "Utils/Math/Common.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <string_view>
#include <vector>

using namespace Falcor;

namespace
{
// Match the two float3 fields in OceanVertex and one uint3 per triangle.
using Vertex = std::array<float, 6>;
using Triangle = std::array<uint32_t, 3>;
static_assert(sizeof(Vertex) == 24 && sizeof(Triangle) == 12);

// The original sand mesh has two extra floats per vertex and a trailing
// face_indices integer per face. Neither is used by the constant sand material.
template<bool IsCoast>
struct MoanaPly
{
    using PlyVertex = std::array<float, IsCoast ? 8 : 6>;
    using PlyFace = std::array<uint8_t, IsCoast ? 17 : 13>;
    static_assert(sizeof(PlyVertex) == (IsCoast ? 32 : 24) && sizeof(PlyFace) == (IsCoast ? 17 : 13));

    std::ifstream file;
    uint32_t vertexCount, triangleCount;

    explicit MoanaPly(const std::filesystem::path& path) : file(path, std::ios::binary)
    {
        FALCOR_CHECK(file, "Cannot open Moana mesh {}", path.string());
        auto line = [&]()
        {
            std::string s;
            do
            {
                FALCOR_CHECK(std::getline(file, s), "Truncated PLY header in {}", path.string());
                if (!s.empty() && s.back() == '\r') s.pop_back();
            } while (s.compare(0, 8, "comment ") == 0);
            return s;
        };
        auto expect = [&](std::string_view property)
        {
            FALCOR_CHECK(line() == property, "Expected '{}' in Moana mesh {}", property, path.string());
        };
        auto count = [&](std::string_view prefix)
        {
            const std::string s = line();
            FALCOR_CHECK(s.compare(0, prefix.size(), prefix) == 0, "Expected '{}' in {}", prefix, path.string());
            uint32_t n = 0;
            const auto end = s.data() + s.size();
            const auto result = std::from_chars(s.data() + prefix.size(), end, n);
            FALCOR_CHECK(result.ec == std::errc{} && result.ptr == end && n > 0, "Invalid PLY count in {}", path.string());
            return n;
        };
        expect("ply");
        expect("format binary_little_endian 1.0");
        vertexCount = count("element vertex ");
        for (auto name : {"x", "y", "z", "nx", "ny", "nz"})
            expect(std::string("property float ") + name);
        if constexpr (IsCoast)
        {
            expect("property float u");
            expect("property float v");
        }
        triangleCount = count("element face ");
        expect("property list uint8 int vertex_indices");
        if constexpr (IsCoast) expect("property int face_indices");
        expect("end_header");
        const uint64_t bodySize = uint64_t(vertexCount) * sizeof(PlyVertex) + uint64_t(triangleCount) * sizeof(PlyFace);
        FALCOR_CHECK(uint64_t(file.tellg()) + bodySize == std::filesystem::file_size(path), "Unexpected PLY size in {}", path.string());
    }

    void upload(RenderContext* context, Buffer* vertices, Buffer* indices, uint32_t vertexBase, uint32_t faceBase)
    {
        constexpr uint32_t chunkSize = 65536;
        std::vector<Vertex> points(chunkSize);
        std::vector<PlyVertex> coastPoints(IsCoast ? chunkSize : 0);
        for (uint32_t i = 0; i < vertexCount; )
        {
            const uint32_t n = std::min(chunkSize, vertexCount - i);
            if constexpr (IsCoast)
            {
                FALCOR_CHECK(file.read(reinterpret_cast<char*>(coastPoints.data()), n * sizeof(PlyVertex)), "Truncated coast vertices");
                for (uint32_t j = 0; j < n; ++j)
                    std::copy_n(coastPoints[j].begin(), points[j].size(), points[j].begin());
            }
            else
            {
                FALCOR_CHECK(file.read(reinterpret_cast<char*>(points.data()), n * sizeof(Vertex)), "Truncated ocean vertices");
            }
            for (uint32_t j = 0; j < n; ++j)
                for (float v : points[j])
                    FALCOR_CHECK(std::isfinite(v), "Non-finite Moana vertex {}", vertexBase + i + j);
            context->updateBuffer(vertices, points.data(), (vertexBase + i) * sizeof(Vertex), n * sizeof(Vertex));
            i += n;
        }

        std::vector<PlyFace> faces(chunkSize);
        std::vector<Triangle> triangles(chunkSize);
        for (uint32_t i = 0; i < triangleCount; )
        {
            const uint32_t n = std::min(chunkSize, triangleCount - i);
            FALCOR_CHECK(file.read(reinterpret_cast<char*>(faces.data()), n * sizeof(PlyFace)), "Truncated Moana faces");
            for (uint32_t j = 0; j < n; ++j)
            {
                FALCOR_CHECK(faces[j][0] == 3, "Moana face {} is not triangular", faceBase + i + j);
                // The leading byte count makes each PLY index triplet unaligned.
                std::memcpy(triangles[j].data(), faces[j].data() + 1, sizeof(Triangle));
                for (uint32_t& index : triangles[j])
                {
                    FALCOR_CHECK(index < vertexCount, "Invalid index in Moana face {}", faceBase + i + j);
                    index += vertexBase;
                }
            }
            context->updateBuffer(indices, triangles.data(), (faceBase + i) * sizeof(Triangle), n * sizeof(Triangle));
            i += n;
        }
    }
};

ref<RtAccelerationStructure> buildOceanAS(ref<Device> device, RenderContext* context, RtAccelerationStructureBuildInputs inputs)
{
    const bool compact = inputs.kind == RtAccelerationStructureKind::BottomLevel;
    inputs.flags = RtAccelerationStructureBuildFlags::PreferFastTrace;
    if (compact) inputs.flags |= RtAccelerationStructureBuildFlags::AllowCompaction;
    auto allocate = [&](uint64_t bytes)
    {
        auto buffer = device->createBuffer(bytes, ResourceBindFlags::AccelerationStructure, MemoryType::DeviceLocal);
        RtAccelerationStructure::Desc desc;
        desc.setKind(inputs.kind).setBuffer(buffer, 0, bytes);
        return RtAccelerationStructure::create(device, desc);
    };
    const auto info = RtAccelerationStructure::getPrebuildInfo(device.get(), inputs);
    auto result = allocate(info.resultDataMaxSize);
    auto scratch = device->createBuffer(info.scratchDataSize, ResourceBindFlags::UnorderedAccess, MemoryType::DeviceLocal);
    RtAccelerationStructure::BuildDesc build{};
    build.inputs = inputs;
    build.dest = result.get();
    build.scratchData = scratch->getGpuAddress();
    ref<RtAccelerationStructurePostBuildInfoPool> sizes;
    RtAccelerationStructurePostBuildInfoDesc query{};
    if (compact)
    {
        query.type = RtAccelerationStructurePostBuildInfoQueryType::CompactedSize;
        sizes = RtAccelerationStructurePostBuildInfoPool::create(device.get(), {query.type, 1});
        sizes->reset(context);
        query.pool = sizes.get();
    }
    context->buildAccelerationStructure(build, compact ? 1u : 0u, compact ? &query : nullptr);
    context->uavBarrier(result->getDesc().getBuffer().get());
    if (compact)
    {
        const uint64_t bytes = align_to(kAccelerationStructureByteAlignment, sizes->getElement(context, 0));
        FALCOR_CHECK(bytes > 0, "Moana mesh BLAS build failed");
        if (bytes < info.resultDataMaxSize)
        {
            auto packed = allocate(bytes);
            context->copyAccelerationStructure(packed.get(), result.get(), RenderContext::RtAccelerationStructureCopyMode::Compact);
            context->uavBarrier(packed->getDesc().getBuffer().get());
            context->submit(true);
            return packed;
        }
    }
    context->submit(true);
    return result;
}
} // namespace

OceanMesh::OceanMesh(
    ref<Device> device,
    RenderContext* context,
    const std::filesystem::path& oceanDirectory,
    const std::filesystem::path& coastFile
)
{
    FALCOR_CHECK(device->isFeatureSupported(Device::SupportedFeatures::RaytracingTier1_1), "Ocean mesh requires inline ray queries.");
    MoanaPly<false> first(oceanDirectory / "osOcean_geometry_00001.ply");
    MoanaPly<false> second(oceanDirectory / "osOcean_geometry_00002.ply");
    std::optional<MoanaPly<true>> coast;
    if (!coastFile.empty()) coast.emplace(coastFile);
    const auto nv = uint64_t(first.vertexCount) + second.vertexCount + (coast ? coast->vertexCount : 0);
    const auto nt = uint64_t(first.triangleCount) + second.triangleCount + (coast ? coast->triangleCount : 0);
    FALCOR_CHECK(nv * sizeof(Vertex) <= UINT32_MAX && nt * sizeof(Triangle) <= UINT32_MAX, "Moana mesh exceeds GPU buffer limits");
    vertexCount = first.vertexCount + second.vertexCount;
    triangleCount = first.triangleCount + second.triangleCount;
    coastTriangleCount = coast ? coast->triangleCount : 0;
    vertices = device->createStructuredBuffer(sizeof(Vertex), uint32_t(nv), ResourceBindFlags::ShaderResource);
    indices = device->createStructuredBuffer(sizeof(Triangle), uint32_t(nt), ResourceBindFlags::ShaderResource);
    first.upload(context, vertices.get(), indices.get(), 0, 0);
    second.upload(context, vertices.get(), indices.get(), first.vertexCount, first.triangleCount);
    if (coast) coast->upload(context, vertices.get(), indices.get(), vertexCount, triangleCount);
    context->resourceBarrier(vertices.get(), Resource::State::NonPixelShader);
    context->resourceBarrier(indices.get(), Resource::State::NonPixelShader);

    // Each BLAS sees only its own indices. Indices already include the vertex
    // offset, so the vertex buffer always starts at the first ocean vertex.
    auto buildBlas = [&](uint32_t firstTriangle, uint32_t count, uint32_t vertexLimit)
    {
        RtGeometryDesc geometry{};
        geometry.type = RtGeometryType::Triangles;
        geometry.flags = RtGeometryFlags::Opaque;
        auto& triangles = geometry.content.triangles;
        triangles.vertexFormat = ResourceFormat::RGB32Float;
        triangles.vertexData = vertices->getGpuAddress();
        triangles.vertexCount = vertexLimit;
        triangles.vertexStride = sizeof(Vertex);
        triangles.indexFormat = ResourceFormat::R32Uint;
        triangles.indexData = indices->getGpuAddress() + firstTriangle * sizeof(Triangle);
        triangles.indexCount = count * 3;

        RtAccelerationStructureBuildInputs bottom{};
        bottom.kind = RtAccelerationStructureKind::BottomLevel;
        bottom.descCount = 1;
        bottom.geometryDescs = &geometry;
        return buildOceanAS(device, context, bottom);
    };
    mBlas = buildBlas(0, triangleCount, vertexCount);
    if (coast) mCoastBlas = buildBlas(triangleCount, coastTriangleCount, uint32_t(nv));

    // Ocean.slang uses mask 1 for water and 2 for opaque ground. The coast
    // instance's primitive index is relative to the end of the ocean range.
    std::array<RtInstanceDesc, 2> instances{};
    const uint32_t instanceCount = coast ? 2u : 1u;
    for (uint32_t i = 0; i < instanceCount; ++i)
    {
        auto& instance = instances[i];
        instance.transform[0][0] = instance.transform[1][1] = instance.transform[2][2] = 1.0f;
        instance.instanceID = i;
        instance.instanceMask = 1u << i;
        instance.flags = RtGeometryInstanceFlags::TriangleFacingCullDisable;
        instance.accelerationStructure = (i == 0 ? mBlas : mCoastBlas)->getGpuAddress();
    }
    auto instanceBuffer = device->createBuffer(
        instanceCount * sizeof(RtInstanceDesc), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, instances.data()
    );
    context->resourceBarrier(instanceBuffer.get(), Resource::State::NonPixelShader);
    RtAccelerationStructureBuildInputs top{};
    top.kind = RtAccelerationStructureKind::TopLevel;
    top.descCount = instanceCount;
    top.instanceDescs = instanceBuffer->getGpuAddress();
    tlas = buildOceanAS(device, context, top);
    // Drain deferred releases before the voxel grids are loaded.
    device->wait();
    logInfo("Ocean: {} vertices, {} triangles, {} MiB compacted BLAS", vertexCount, triangleCount, mBlas->getDesc().getSize() >> 20);
    if (coast)
        logInfo("Coast: {} vertices, {} triangles, {} KiB compacted BLAS ({})",
                coast->vertexCount, coastTriangleCount, mCoastBlas->getDesc().getSize() >> 10, coastFile.string());
}

void OceanMesh::bind(const ShaderVar& root) const
{
    root["oceanAS"].setAccelerationStructure(tlas);
    root["oceanVertices"] = vertices;
    root["oceanIndices"] = indices;
}
