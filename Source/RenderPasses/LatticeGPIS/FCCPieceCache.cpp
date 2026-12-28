#include "FCCPieceCache.h"
#include <algorithm>
#include <cmath>

using namespace Falcor;

std::unique_ptr<FCCPieceCache> FCCPieceCache::create(
    ref<Device> device, float2 pitch, uint2 levels, const std::vector<int32_t>& tags,
    const std::vector<uint4>& layouts, const uint4* dims, float2 widths, const float3* size, uint64_t residentBytes, uint32_t pageLog, bool bounds)
{
    // Large fields can still use the coefficient cache without materializing
    // every polynomial. Bound the directory before making host allocations.
    constexpr uint64_t maxDirectory = 1ull << 24;
    constexpr uint32_t pieceBytes = 16 * sizeof(float);
    const uint64_t cubeBytes = 5 * pieceBytes + sizeof(uint4) + (bounds ? sizeof(float2) : 0u);
    const uint64_t budget = std::min<uint64_t>(256ull << 20, (4ull << 30) - residentBytes);
    auto fallback = []() -> std::unique_ptr<FCCPieceCache> {
        logWarning("FCC polynomial cache over budget. Tracing with sparse coefficients.");
        return nullptr;
    };

    std::vector<uint4> lookup(layouts.size());
    std::vector<uint32_t> directory;
    std::vector<uint4> cubes;
    for (uint32_t id = 0; id < 2; ++id)
    {
        const uint32_t first = id == 0 ? 0u : levels.x;
        const uint4 dim = dims[id];
        const uint32_t tiles = dim.x * dim.y * dim.z;
        // Only levels used for tracing need a directory. Parent-only levels
        // still supply the exact refined nodal coefficients.
        for (uint32_t i = 0; i < tiles; ++i)
        {
            int level = tags[dim.w + i];
            if (level < 0) continue;
            const uint32_t layout = first + level;
            uint4& grid = lookup[layout];
            const double scale = std::ldexp(1., -level);
            const double step = widths[id] * scale / pitch[id];
            if (!grid.x)
            {
                uint64_t count = 1;
                for (int a = 0; a < 3; ++a)
                {
                    // Partial edge tiles need no polynomials outside the field.
                    double n = std::ceil(double(size[id][a]) * scale / pitch[id]) + 2.;
                    if (n > maxDirectory || count * uint64_t(n) > maxDirectory) return fallback();
                    count *= uint64_t(n);
                    grid[a] = uint32_t(n);
                }
                if (directory.size() + count > maxDirectory) return fallback();
                grid.w = uint32_t(directory.size());
                directory.resize(directory.size() + size_t(count), 0u);
            }

            // The x origin at level l is shifted by 1-2^-l in lattice
            // coordinates. +1 includes cube -1. Cover both sides of tile
            // faces, including the last clamped midpoint of an interval.
            uint3 cell(i % dim.x, (i / dim.x) % dim.y, i / (dim.x * dim.y));
            uint3 lo, hi;
            for (int a = 0; a < 3; ++a)
            {
                double begin = step * cell[a] - (a == 0 ? 1. - scale : 0.);
                double end = std::min(step * (cell[a] + 1.), double(size[id][a]) * scale / pitch[id])
                           - (a == 0 ? 1. - scale : 0.);
                double guard = 1.e-4 + 2.e-6 * std::max(1., end);
                lo[a] = uint32_t(std::max(0., std::floor(begin - guard) + 1.));
                hi[a] = std::min(grid[a] - 1u, uint32_t(std::floor(end + guard) + 1.));
            }
            for (uint32_t z = lo.z; z <= hi.z; ++z)
                for (uint32_t y = lo.y; y <= hi.y; ++y)
                {
                    uint32_t row = grid.w + grid.x * (y + grid.y * z);
                    for (uint32_t x = lo.x; x <= hi.x; ++x)
                    {
                        auto& index = directory[row + x];
                        if (index) continue;
                        if ((cubes.size() + 1) * cubeBytes > budget) return fallback();
                        cubes.emplace_back(x, y, z, layout);
                        index = uint32_t(cubes.size());
                    }
                }
        }
    }
    const uint64_t bytes = 4ull * directory.size() + sizeof(uint4) * lookup.size() + cubes.size() * cubeBytes;
    if (cubes.empty() || bytes > budget) return fallback();
    auto cache = std::make_unique<FCCPieceCache>();
    cache->mBytes = bytes;
    auto upload = [&](const auto& data) {
        return device->createStructuredBuffer(uint32_t(sizeof(data[0])), uint32_t(data.size()),
                                             ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    cache->mCubes = upload(cubes);
    cache->mDirectory = upload(directory);
    cache->mLayouts = upload(lookup);
    cache->mPieces = device->createStructuredBuffer(pieceBytes, uint32_t(cubes.size()) * 5u);
    DefineList defines;
    defines.add("RC_FCC_SPARSE", "1");
    defines.add("RC_FCC_PAGE_LOG", std::to_string(pageLog));
    if (bounds)
    {
        cache->mBounds = device->createStructuredBuffer(sizeof(float2), uint32_t(cubes.size()));
        defines.add("RC_FCC_PIECE_BOUNDS", "1");
    }
    cache->mBuild = ComputePass::create(device, "RenderPasses/LatticeGPIS/FCCPieces.cs.slang", "main", defines);
    logInfo("FCC polynomial cache: {} cubes, {} polynomials, {} bytes including indices.", cubes.size(), cubes.size()*5, bytes);
    return cache;
}

void FCCPieceCache::build(RenderContext* context, Buffer* coefficients, Buffer* pages, Buffer* layouts) const
{
    auto r = mBuild->getRootVar();
    r["gFccCache"] = ref<Buffer>(coefficients);
    r["gFccPageMap"] = ref<Buffer>(pages);
    r["gFccPageLayouts"] = ref<Buffer>(layouts);
    r["gCubes"] = mCubes;
    r["gPieces"] = mPieces;
    if (mBounds) r["gBounds"] = mBounds;
    r["gCubeCount"] = mCubes->getElementCount();
    mBuild->execute(context, uint3(mCubes->getElementCount(), 1, 5));
}

void FCCPieceCache::bindBounds(const ShaderVar& r) const
{
    r["gFccCubeLayouts"] = mLayouts;
    r["gFccCubeMap"] = mDirectory;
    r["gBounds"] = mBounds;
}

void FCCPieceCache::bind(const ShaderVar& r) const
{
    r["gFccCubeLayouts"] = mLayouts;
    r["gFccCubeMap"] = mDirectory;
    r["gFccPieces"] = mPieces;
}
