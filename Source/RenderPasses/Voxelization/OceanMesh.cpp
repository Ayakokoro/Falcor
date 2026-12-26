#include "OceanMesh.h"
#include "MoanaOceanSeams.h"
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

    void upload(RenderContext* context, Buffer* vertices, Buffer* indices, uint32_t vertexBase, uint32_t faceBase,
                bool stitch = false)
    {
        // Only the smaller outer tile needs its vertices and faces together.
        // Continue streaming the dense inner ocean and all opaque terrain.
        const uint32_t chunkSize = stitch ? std::max(vertexCount, triangleCount) : 65536u;
        std::vector<Vertex> points(std::min(vertexCount, chunkSize));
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
            if (!stitch)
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
            if (stitch)
            {
                auto pairs = MoanaWater::stitchOuterOcean(vertexCount, triangleCount,
                    [&](size_t v) { return points[v].data(); },
                    [&](size_t f) {
                        Triangle indices = triangles[f];
                        for (auto& index : indices) index -= vertexBase;
                        return indices;
                    });
                logInfo("Moana outer ocean stitched {} vertex pairs", pairs);
                context->updateBuffer(vertices, points.data(), vertexBase * sizeof(Vertex), vertexCount * sizeof(Vertex));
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
// RGP1 stores one square tile of linear RGB floats per pair of consecutive
// triangles. The exporter checks the vertex order and UV layout of every pair.
uint32_t loadQuadColors(const std::filesystem::path& path, uint32_t triangles, std::vector<float3>& texels)
{
    if (path.empty()) return 0;
    static_assert(sizeof(float3) == 12);
    std::ifstream file(path, std::ios::binary);
    std::array<uint32_t, 4> header{};
    file.read(reinterpret_cast<char*>(header.data()), sizeof(header));
    const auto [magic, count, side, channels] = header;
    FALCOR_CHECK(file && magic == 0x31504752 && count * 2ull == triangles && channels == 3 &&
                 side >= 1 && side <= 16 && (side & (side - 1)) == 0, "Invalid ground quad colors in {}", path.string());
    const uint64_t size = uint64_t(count) * side * side;
    FALCOR_CHECK((size + texels.size()) * sizeof(float3) <= UINT32_MAX &&
                 std::filesystem::file_size(path) == sizeof(header) + size * sizeof(float3),
                 "Invalid ground quad color size in {}", path.string());
    const size_t start = texels.size();
    texels.resize(start + size);
    file.read(reinterpret_cast<char*>(texels.data() + start), size * sizeof(float3));
    FALCOR_CHECK(file.good(), "Could not read ground quad colors in {}", path.string());
    for (size_t i = start; i < texels.size(); ++i)
        FALCOR_CHECK(all(texels[i] >= 0.f) && all(texels[i] <= 1.f), "Invalid ground reflectance in {}", path.string());
    logInfo("Ground quad colors: {} faces at {}x{} ({})", count, side, side, path.string());
    return side;
}
} // namespace

OceanMesh::OceanMesh(
    ref<Device> device,
    RenderContext* context,
    const std::filesystem::path& oceanDirectory,
    const std::vector<CoastSurface>& surfaces,
    bool stitchOuterTile
)
    : directory(oceanDirectory), coastSurfaces(surfaces), stitched(stitchOuterTile)
{
    FALCOR_CHECK(device->isFeatureSupported(Device::SupportedFeatures::RaytracingTier1_1), "Ocean mesh requires inline ray queries.");
    MoanaPly<false> first(oceanDirectory / "osOcean_geometry_00001.ply");
    MoanaPly<false> second(oceanDirectory / "osOcean_geometry_00002.ply");
    std::vector<MoanaPly<true>> coast;
    coast.reserve(surfaces.size());
    auto nv = uint64_t(first.vertexCount) + second.vertexCount;
    auto nt = uint64_t(first.triangleCount) + second.triangleCount;
    for (const auto& surface : surfaces)
    {
        auto& ply = coast.emplace_back(surface.file);
        nv += ply.vertexCount;
        nt += ply.triangleCount;
    }
    FALCOR_CHECK(nv * sizeof(Vertex) <= UINT32_MAX && nt * sizeof(Triangle) <= UINT32_MAX, "Moana mesh exceeds GPU buffer limits");
    vertexCount = first.vertexCount + second.vertexCount;
    triangleCount = first.triangleCount + second.triangleCount;
    coastTriangleCount = uint32_t(nt) - triangleCount;
    vertices = device->createStructuredBuffer(sizeof(Vertex), uint32_t(nv), ResourceBindFlags::ShaderResource);
    indices = device->createStructuredBuffer(sizeof(Triangle), uint32_t(nt), ResourceBindFlags::ShaderResource);
    first.upload(context, vertices.get(), indices.get(), 0, 0);
    second.upload(context, vertices.get(), indices.get(), first.vertexCount, first.triangleCount, stitched);
    if (!coast.empty())
    {
        // All opaque surfaces share a single BLAS. Store one exclusive global
        // triangle end per material in the same order as the uploaded PLYs.
        struct CoastMaterial { float3 albedo; uint32_t endTriangle; uint32_t firstTriangle, colorOffset, tileSide, pad; };
        static_assert(sizeof(CoastMaterial) == 32);
        std::vector<CoastMaterial> materials;
        std::vector<float3> colors;
        uint32_t vertexBase = vertexCount, triangleBase = triangleCount;
        for (size_t i = 0; i < coast.size(); ++i)
        {
            coast[i].upload(context, vertices.get(), indices.get(), vertexBase, triangleBase);
            vertexBase += coast[i].vertexCount;
            const uint32_t firstTriangle = triangleBase;
            const uint32_t colorOffset = uint32_t(colors.size());
            const uint32_t side = loadQuadColors(surfaces[i].quadColors, coast[i].triangleCount, colors);
            triangleBase += coast[i].triangleCount;
            materials.push_back({surfaces[i].albedo, triangleBase, firstTriangle, colorOffset, side, 0});
            logInfo("Ground: {} triangles ({})", coast[i].triangleCount, surfaces[i].file.string());
        }
        mCoastMaterials = device->createStructuredBuffer(sizeof(CoastMaterial), uint32_t(materials.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, materials.data());
        if (colors.empty()) colors.emplace_back(0.f);
        mCoastColors = device->createStructuredBuffer(sizeof(float3), uint32_t(colors.size()),
            ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, colors.data());
    }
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
    if (!coast.empty()) mCoastBlas = buildBlas(triangleCount, coastTriangleCount, uint32_t(nv));

    // Ocean.slang uses mask 1 for water and 2 for opaque ground. The coast
    // instance's primitive index is relative to the end of the ocean range.
    std::array<RtInstanceDesc, 2> instances{};
    const uint32_t instanceCount = coast.empty() ? 1u : 2u;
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
    if (!coast.empty())
        logInfo("Coast: {} vertices, {} triangles, {} KiB compacted BLAS ({} surfaces)",
                nv - vertexCount, coastTriangleCount, mCoastBlas->getDesc().getSize() >> 10, coast.size());
}

void OceanMesh::bind(const ShaderVar& root) const
{
    root["oceanAS"].setAccelerationStructure(tlas);
    root["oceanVertices"] = vertices;
    root["oceanIndices"] = indices;
    if (mCoastMaterials)
    {
        root["coastMaterials"] = mCoastMaterials;
        root["coastColors"] = mCoastColors;
        root["CB"]["coastFirstTriangle"] = triangleCount;
        root["CB"]["coastMaterialCount"] = mCoastMaterials->getElementCount();
    }
}
