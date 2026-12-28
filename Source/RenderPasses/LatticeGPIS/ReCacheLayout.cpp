#include "ReCacheLayout.h"
#include "TabulatedGPIS.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace Falcor;

namespace
{
constexpr char kSetupShader[] = "RenderPasses/LatticeGPIS/ReCacheSetup.cs.slang";
constexpr uint32_t kMaxMapEntries = 4'000'000;
constexpr uint64_t kMaxCacheBytes = 4ull << 30;
constexpr uint32_t kBrickCells = 15; // 16^3 nodes with one shared boundary plane
constexpr uint32_t kGroupSize = 128;

struct Tile
{
    float3 origin;
    float gradBound;
    uint32_t n, objectID, cornerBase, voxelBase;
};
static_assert(sizeof(Tile) == 32);

uint3 coord(uint32_t index, uint3 dims)
{
    return uint3(index % dims.x, (index / dims.x) % dims.y, index / (dims.x * dims.y));
}

void dispatchGroups(const ref<ComputePass>& pass, RenderContext* ctx, uint32_t count)
{
    const uint32_t row = std::min(count, 65535u);
    pass->getRootVar()["gRcGroupCount"] = count;
    pass->getRootVar()["gRcRow"] = row;
    pass->execute(ctx, uint3(row * kGroupSize, (count + row - 1u) / row, 1u));
}

// The Dragon mean alone has ~1.5 billion nodes. Read back one reduction per
// brick, never a dense copy of the field or per-voxel classification masks.
std::vector<float4> reduceTiles(ref<Device> device, RenderContext* ctx, const TabulatedGPIS& field,
                               uint32_t id, float band, float width, uint3 dims)
{
    const auto& h = field.header(id);
    const float widthInCells = width / h.voxelWidth;
    uint3 bricks;
    for (int i = 0; i < 3; ++i)
    {
        // Fractional tile boundaries and a small numeric guard on both ends.
        uint32_t span = uint32_t(std::min(std::ceil(widthInCells) + 2.f, float(h.size[0][i] - 1)));
        bricks[i] = (span + kBrickCells - 1u) / kBrickCells;
    }
    const uint32_t dense = dims.x * dims.y * dims.z;
    const uint64_t perTile = uint64_t(bricks.x) * bricks.y * bricks.z;
    FALCOR_CHECK(perTile * dense <= UINT32_MAX / sizeof(float4), "ReCache tile reduction exceeds buffer capacity.");
    const uint32_t count = uint32_t(perTile * dense);
    auto records = device->createStructuredBuffer(sizeof(float4), count, ResourceBindFlags::UnorderedAccess);
    auto pass = ComputePass::create(device, kSetupShader, "reduceBricks");
    auto vars = pass->getRootVar();
    field.bind(vars["gField"]);
    vars["gRcDims"] = dims;
    vars["gRcBricks"] = bricks;
    vars["gRcObject"] = id;
    vars["gRcBand"] = band;
    vars["gRcWidthInCells"] = widthInCells;
    vars["gRcRecords"] = records;
    dispatchGroups(pass, ctx, count);
    auto raw = records->getElements<float4>();
    // Each record contains the minimum of mu-band*sigma, the minimum
    // of -mu-band*sigma, the minimum length, and an upper gradient bound.
    for (uint32_t i = 0; i < dense; ++i)
    {
        auto p = raw.data() + i * perTile;
        float4 value = p[0];
        for (uint32_t b = 1; b < perTile; ++b)
        {
            value.x = std::min(value.x, p[b].x);
            value.y = std::min(value.y, p[b].y);
            value.z = std::min(value.z, p[b].z);
            value.w = std::max(value.w, p[b].w);
        }
        raw[i] = value;
    }
    raw.resize(dense);
    return raw;
}

// Expand a box minimum of radius r to radius 2r (0 -> 1 on the first
// iteration). Three 1D passes include edge and corner neighbours as well
// as faces. Clamping at the object boundary mirrors the parameter sampler.
void expandFCCMinima(std::vector<float>& values, std::vector<float>& scratch, uint3 dims, uint32_t shift)
{
    uint32_t stride = 1;
    for (int axis = 0; axis < 3; ++axis)
    {
        uint32_t n = dims[axis];
        if (n == 1) continue;
        for (uint32_t i = 0; i < values.size(); ++i)
        {
            uint32_t x = (i / stride) % n;
            float lo = values[i - std::min(x, shift) * stride];
            float hi = values[i + std::min(n - 1 - x, shift) * stride];
            scratch[i] = std::min(values[i], std::min(lo, hi));
        }
        values.swap(scratch);
        stride *= n;
    }
}
}

std::vector<int32_t> classifyFCCTiles(ref<Device> device, RenderContext* ctx, const TabulatedGPIS& field,
                                      uint32_t id, float band, float pitch, uint32_t levels, float& width, uint3& dims)
{
    FALCOR_CHECK(std::isnormal(width) && width > 0.f && levels > 0, "Invalid FCC tile layout.");
    const auto& h = field.header(id);
    const float3 size = field.validCells(id) * h.voxelWidth;
    for (;;)
    {
        double entries = 1.;
        for (int a = 0; a < 3; ++a)
        {
            double n = std::ceil(double(size[a]) / width);
            dims[a] = uint32_t(std::clamp(n, 1., double(kMaxMapEntries + 1u)));
            entries *= dims[a];
        }
        if (entries <= kMaxMapEntries) break;
        width *= 2.f;
        FALCOR_CHECK(std::isfinite(width), "FCC tile map size overflow.");
    }

    const auto stats = reduceTiles(device, ctx, field, id, band, width, dims);
    std::vector<int32_t> map(stats.size(), 0);
    for (uint32_t i = 0; i < stats.size(); ++i)
    {
        // reduceBricks includes all trilinear basis nodes intersecting the
        // tile and a relative FP guard. This is a statistical band test.
        if (stats[i].x > 0.f) map[i] = -1;
        else if (stats[i].y > 0.f) map[i] = -2;
    }
    if (levels == 1) return map;

    // Include even culled tiles: their coefficients can influence a retained
    // tile. Every level m site contributing inside the tile lies within 2h_m
    // of it on each axis (M6 support). Over this expanded box the trilinear
    // ell is bounded below by the smallest basis-node value. If that bound
    // is >= 2 ell_m, all these sites have zero fccLevelWeight at level m.
    std::vector<float> minima(stats.size()), scratch(stats.size());
    for (uint32_t i = 0; i < stats.size(); ++i) minima[i] = stats[i].z;
    const uint32_t maxRadius = std::max({dims.x, dims.y, dims.z}) - 1;
    uint32_t radius = 0;
    for (uint32_t level = 1; level < levels; ++level)
    {
        const double support = std::ldexp(double(pitch), int(level)); // 2 h_(level-1)
        while (radius < maxRadius && double(radius) * width < support)
        {
            const uint32_t shift = std::max(radius, 1u);
            expandFCCMinima(minima, scratch, dims, shift);
            radius += shift;
        }
        const float threshold = std::ldexp(h.minEll, int(level));
        bool advanced = false;
        for (uint32_t i = 0; i < map.size(); ++i)
        {
            if (map[i] != int32_t(level - 1) || minima[i] < threshold) continue;
            map[i] = int32_t(level);
            advanced = true;
        }
        if (!advanced) break;
    }
    return map;
}

ReCacheLayout::ReCacheLayout(ref<Device> device, RenderContext* ctx, const TabulatedGPIS& field,
                             float kappa, float band)
{
    FALCOR_CHECK(std::isfinite(kappa) && kappa > 0.f && std::isfinite(band) && band >= 0.f,
                 "Invalid ReCache density or band.");
    FALCOR_CHECK(!field.hasJointGrid(), "ReCache requires a tabulated scalar GPIS field.");
    std::vector<Tile> tileData;
    std::vector<int32_t> map;
    std::vector<uint2> cornerWork, voxelWork;
    for (uint32_t id = 0; id < field.objectCount(); ++id)
    {
        const auto& h = field.header(id);
        const float3 origin(h.origin[0], h.origin[1], h.origin[2]);
        const float3 size = field.validCells(id) * h.voxelWidth;
        float width = 16.f * h.minEll / kappa;
        FALCOR_CHECK(std::isnormal(width), "Invalid ReCache tile width.");
        // Bound the dense address table independently of the sparse corner pool.
        uint3 dim;
        for (;;)
        {
            double entries = 1.;
            for (int a = 0; a < 3; ++a)
            {
                const double n = std::ceil(double(size[a]) / width);
                dim[a] = uint32_t(std::clamp(n, 1., double(kMaxMapEntries + 1u)));
                entries *= dim[a];
            }
            if (entries <= kMaxMapEntries / field.objectCount()) break;
            width *= 1.26f;
            FALCOR_CHECK(std::isfinite(width), "ReCache tile map size overflow.");
        }
        dims[id] = uint4(dim, uint32_t(map.size()));
        widths[id] = width;
        const auto stats = reduceTiles(device, ctx, field, id, band, width, dim);
        float gradMax = 0.f;
        for (const auto& s : stats)
            if (std::max(s.x, s.y) <= 0.f) gradMax = std::max(gradMax, s.w);

        const float margin = 2.f * h.voxelWidth * gradMax;
        map.resize(map.size() + stats.size(), -1);
        for (uint32_t i = 0; i < stats.size(); ++i)
        {
            const float4 s = stats[i];
            if (std::max(s.x, s.y) > margin) continue;
            const uint32_t n = uint32_t(std::clamp(std::ceil(width * kappa / s.z), 1.f, 16.f));
            const uint32_t voxels = n * n * n, corners = (n + 1u) * (n + 1u) * (n + 1u);
            // Account for all live caches (float4 corners, float2 intervals,
            // uint flags, tile records/flags, chunk list and dense lookup).
            uint64_t bytes = 16ull * (cornerCount + corners) + 12ull * (voxelCount + voxels) +
                             36ull * (tileData.size() + 1) + 4ull * map.size() +
                             8ull * (cornerWork.size() + (corners + 255u) / 256u);
            FALCOR_CHECK(bytes <= kMaxCacheBytes, "ReCache exceeds its 4 GiB cache limit. Lower kappa (currently {}).", kappa);
            const uint32_t tile = uint32_t(tileData.size());
            map[dims[id].w + i] = int32_t(tile);
            const float3 pos = origin + float3(coord(i, dim)) * width;
            tileData.push_back({pos, s.w, n, id, cornerCount, voxelCount});
            for (uint32_t start = 0; start < corners; start += 256)
                cornerWork.emplace_back(tile, start);
            // A large cache voxel can overlap a million mean texels. Assign
            // a group per voxel there, a thread per voxel on fine grids.
            const bool large = width / n > 6.f * h.voxelWidth;
            for (uint32_t start = 0; start < voxels; start += large ? 1u : kGroupSize)
                voxelWork.emplace_back(tile, start | (large ? 0x80000000u : 0u));
            cornerCount += corners;
            voxelCount += voxels;
        }
    }
    tileCount = uint32_t(tileData.size());
    chunkCount = uint32_t(cornerWork.size());
    // Empty bands are valid. Bind real descriptors even if no work is issued.
    if (!tileCount)
    {
        tileData.push_back({});
        cornerWork.emplace_back(0u, 0u);
    }
    auto upload = [&](const auto& data)
    {
        return device->createStructuredBuffer(uint32_t(sizeof(data[0])), uint32_t(data.size()), ResourceBindFlags::ShaderResource,
                                              MemoryType::DeviceLocal, data.data());
    };
    tileMap = upload(map);
    tiles = upload(tileData);
    chunks = upload(cornerWork);
    intervals = device->createStructuredBuffer(sizeof(float2), std::max(voxelCount, 1u),
                                               ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    if (tileCount)
    {
        auto pass = ComputePass::create(device, kSetupShader, "buildIntervals");
        auto vars = pass->getRootVar();
        field.bind(vars["gField"]);
        vars["gRcWidths"] = widths;
        vars["gRcTiles"] = tiles;
        vars["gRcVoxelWork"] = upload(voxelWork);
        vars["gRcIntervals"] = intervals;
        dispatchGroups(pass, ctx, uint32_t(voxelWork.size()));
    }
    logInfo("ReCache: {} of {} tiles, {} corners, {} voxels at {} samples/ell and {} sigma.",
            tileCount, map.size(), cornerCount, voxelCount, kappa, band);
}
