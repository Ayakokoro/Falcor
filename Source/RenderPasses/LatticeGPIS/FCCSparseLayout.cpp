#include "FCCSparseLayout.h"
#include "ReCacheLayout.h"
#include <algorithm>
#include <cmath>

using namespace Falcor;

namespace
{
constexpr uint64_t kBudget = 4ull << 30;

// Addresses and support are in the object's local coordinates.
uint3 pageDims(float3 size, double pitch, uint32_t pageSide)
{
    uint3 n;
    for (int a = 0; a < 3; ++a)
        n[a] = (uint32_t(std::ceil(double(size[a]) / pitch)) + 5 + pageSide - 1) / pageSide;
    return n;
}

uint64_t volume(uint3 n)
{
    return uint64_t(n.x) * n.y * n.z;
}
}

FCCSparseLayout::FCCSparseLayout(ref<Device> device, RenderContext* context, const TabulatedGPIS& field,
                                 float2 pitch, uint2 levels, const FCCSparseOptions& options)
    : mAdaptive(options.adaptive), mHierarchy(options.hierarchy && options.cull)
{
    const auto& [tileSize, band, cull, adaptive, hierarchy, pieces, pieceBounds] = options;
    float3 size[2] = {};
    for (uint32_t id = 0; id < field.objectCount(); ++id)
        size[id] = field.validCells(id) * field.header(id).voxelWidth;

    // Pages normally contain 4^3/2 scalars. Grow them only to bound the
    // dense page directory for scenes with very short correlation lengths.
    for (;; ++mPageLog)
    {
        uint64_t entries = 0;
        for (uint32_t id = 0; id < field.objectCount(); ++id)
            for (uint32_t m = 0; m < levels[id]; ++m)
                entries += volume(pageDims(size[id], std::ldexp(double(pitch[id]), int(m)), 1u << mPageLog));
        if (entries <= (1u << 24)) break;
        FALCOR_CHECK(mPageLog < 6, "FCC sparse directory exceeds 16M entries. Increase the minimum length.");
    }
    uint32_t side = 1u << mPageLog;
    uint32_t perPage = side * side * side / 2;
    std::vector<int32_t> tiles;
    std::vector<uint32_t> pages, work;
    std::vector<uint4> layouts;
    for (uint32_t id = 0; id < field.objectCount(); ++id)
    {
        float width = tileSize * pitch[id];
        uint3 dim;
        auto tags = classifyFCCTiles(device, context, field, id, band, pitch[id], levels[id], width, dim);
        logInfo("FCC sparse object {}: tile side {} finest steps, grid {} x {} x {}.", id,
                uint32_t(std::round(width / pitch[id])), dim.x, dim.y, dim.z);
        mTileDims[id] = uint4(dim, uint32_t(tiles.size()));
        mWidths[id] = width;
        tiles.insert(tiles.end(), tags.begin(), tags.end());
        mFirstLayout[id] = uint32_t(layouts.size());
        layouts.resize(layouts.size() + levels[id]);
        std::vector<uint32_t> histogram(levels[id], 0);
        for (int tag : tags) if (tag >= 0) { ++histogram[tag]; ++activeTiles; }
        uint4 parent = {};
        for (uint32_t remaining = levels[id]; remaining > 0; --remaining)
        {
            uint32_t level = remaining - 1;
            double step = std::ldexp(double(pitch[id]), int(level));
            uint3 dims = pageDims(size[id], step, side);
            uint32_t base = uint32_t(pages.size());
            uint4 layout(dims, base);
            layouts[mFirstLayout[id] + level] = layout;
            pages.resize(pages.size() + size_t(volume(dims)), 0);

            // M6 support is within two sites per axis. The same world box
            // expanded at each parent pitch covers every refinement tap:
            // |x-j| <= 2h, |j-k| <= 2h implies |x-k| <= 2(2h).
            // Mark the union first, so neighbours never store separate halos.
            for (uint32_t t = 0; t < tags.size(); ++t)
            {
                if (tags[t] < 0 || uint32_t(tags[t]) > level) continue;
                uint3 cell(t % dim.x, (t / dim.x) % dim.y, t / (dim.x * dim.y));
                uint3 lo, hi;
                for (int a = 0; a < 3; ++a)
                {
                    double origin = a == 0 ? step - pitch[id] : 0.;
                    double begin = (double(cell[a]) * width - origin) / step;
                    double end = (std::min(double(size[id][a]), double(cell[a] + 1) * width) - origin) / step;
                    // Sites are floor(q) + [-1, 2] on both reflected and regular
                    // cubes. Add the packed +2 padding before rounding to pages.
                    // Rounding the lower support to -2 first would reserve an
                    // entire extra page at every aligned lower tile face.
                    double guard = 1.e-5 + 5.e-7 * std::max(1., end);
                    lo[a] = uint32_t(std::max(0., std::floor(begin - guard) + 1.)) >> mPageLog;
                    hi[a] = std::min(dims[a] - 1, uint32_t(std::floor(end + guard) + 4) >> mPageLog);
                }
                for (uint32_t z = lo.z; z <= hi.z; ++z)
                    for (uint32_t y = lo.y; y <= hi.y; ++y)
                    {
                        auto start = base + dims.x * (y + dims.y * z);
                        std::fill(pages.begin() + start + lo.x, pages.begin() + start + hi.x + 1, 1u);
                    }
            }
            uint32_t first = uint32_t(work.size());
            for (uint32_t p = base; p < pages.size(); ++p)
            {
                if (pages[p] == 0) continue;
                FALCOR_CHECK(uint64_t(slots) + perPage <= kBudget / sizeof(float),
                             "Sparse FCC coefficients exceed 4 GiB. Reduce tile size or use direct evaluation.");
                pages[p] = slots;
                slots += perPage;
                work.push_back(p - base);
            }
            uint32_t count = uint32_t(work.size()) - first;
            if (count) mDispatches.push_back({layout, parent, id, level, first, count});
            parent = layout;
            logInfo("FCC sparse object {}, level {}: {} tracing tiles, {} of {} coefficient pages.",
                    id, level, histogram[level], count, volume(dims));
        }
    }
    totalTiles = uint32_t(tiles.size());
    if (work.empty()) work.push_back(0); // Valid binding for an entirely empty band.
    metadataBytes = 4ull * (tiles.size() + pages.size() + work.size()) + sizeof(uint4) * layouts.size();
    FALCOR_CHECK(metadataBytes + uint64_t(slots) * sizeof(float) <= kBudget, "Sparse FCC allocation exceeds 4 GiB.");
    auto upload = [&](const auto& data) {
        return device->createStructuredBuffer(uint32_t(sizeof(data[0])), uint32_t(data.size()),
                                             ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, data.data());
    };
    mPages = upload(pages);
    mWork = upload(work);
    mLayouts = upload(layouts);
    const uint4 originalDims[2] = {mTileDims[0], mTileDims[1]};
    const float2 originalWidths = mWidths;
    if ((cull || adaptive) && activeTiles)
        prepareSkipping(device, context, field, pitch, tiles);
    else
    {
        mHierarchy = false;
        mTiles = upload(tiles);
    }
    if (pieces && activeTiles)
        mPieceCache = FCCPieceCache::create(device, pitch, levels, tiles, layouts, originalDims, originalWidths, size,
                                           metadataBytes + 4ull * slots, mPageLog, cull && pieceBounds);
    if (mFlagTiles)
    {
        DefineList flagDefines;
        addDefines(flagDefines);
        if (cull) flagDefines.add("RC_FCC_CULL", "1");
        if (mPieceCache && mPieceCache->hasBounds()) flagDefines.add("RC_FCC_PIECE_BOUNDS", "1");
        mFlagPass = ComputePass::create(device, "RenderPasses/LatticeGPIS/FCCFlags.cs.slang", "main", flagDefines);
        // The adaptive-only map contains just static mean slope bounds.
        if (!cull)
        {
            flag(context, nullptr);
            // The packed slope map is sufficient for all subsequent frames.
            metadataBytes -= mFlagTiles->getSize() + mIntervals->getSize();
            mFlagPass.reset();
            mFlagTiles.reset();
            mIntervals.reset();
        }
    }
    logInfo("FCC sparse: {} of {} tiles, {} sigma, page side {}, {} coefficient slots, {} metadata bytes.",
            activeTiles, totalTiles, band, side, slots, metadataBytes);
}

void FCCSparseLayout::addDefines(DefineList& defines) const
{
    defines.add("RC_FCC_SPARSE", "1");
    if (mAdaptive) defines.add("RC_FCC_ADAPTIVE", "1");
    if (mHierarchy) defines.add("RC_FCC_HIERARCHY", "1");
    defines.add("RC_FCC_PAGE_LOG", std::to_string(mPageLog));
}

void FCCSparseLayout::bind(const ShaderVar& r) const
{
    r["gFccTileDims"][0] = mTileDims[0];
    r["gFccTileDims"][1] = mTileDims[1];
    r["gFccTileWidths"] = mWidths;
    r["gFccFirstLayout"] = mFirstLayout;
    r["gFccPageLayouts"] = mLayouts;
    r["gFccTileMap"] = mTiles;
    r["gFccPageMap"] = mPages;
}

void FCCSparseLayout::generate(RenderContext* context, ComputePass* pass, Buffer* output) const
{
    auto r = pass->getRootVar();
    r["gFccPageMap"] = mPages;
    r["gFccWork"] = mWork;
    for (const auto& d : mDispatches)
    {
        // A large mug can need hundreds of millions of 381-tap filters.
        // Bound each GPU submission even when all pages belong to one level.
        const uint32_t slotsPerPage = 1u << (3*mPageLog - 1);
        const uint32_t batchPages = (1u << 24) / slotsPerPage;
        r["gFccLayout"] = d.layout;
        r["gFccParentLayout"] = d.parent;
        r["gFccObject"] = d.id;
        r["gFccLevel"] = d.level;
        if (d.parent.x) context->uavBarrier(output);
        for (uint32_t offset = 0; offset < d.pages; offset += batchPages)
        {
            const uint32_t count = std::min(d.pages - offset, batchPages) * slotsPerPage;
            const uint32_t row = std::min(65535u * 128u, count);
            r["gFccFirstPage"] = d.firstPage + offset;
            r["gFccRow"] = row;
            r["gFccCount"] = count;
            pass->execute(context, uint3(row, (count + row - 1u) / row, 1));
            if (offset + batchPages < d.pages) context->submit();
        }
    }
}

// Keep subdivision independent of the coefficient lattice. The trace DDA
// reads a single tag per subcell, while only static in-band tiles own
// interval records and contribute work to the per-realization dispatch.
void FCCSparseLayout::prepareSkipping(ref<Device> device, RenderContext* context, const TabulatedGPIS& field,
                                      float2 pitch, const std::vector<int32_t>& tags)
{
    // Same binary layout as RCTile, with local origin and two unused
    // members of buildIntervals repurposed as level and linear index.
    struct FlagTile
    {
        float3 local;
        float level;
        uint32_t n, objectID, index, voxelBase;
    };
    static_assert(sizeof(FlagTile) == 32);
    std::vector<FlagTile> tiles;
    std::vector<uint2> jobs;
    std::vector<int32_t> map;
    uint32_t count = 0;
    float2 coarseWidths = mWidths;
    mPitch = pitch;
    for (uint32_t id = 0; id < field.objectCount(); ++id)
    {
        const uint3 dim(mTileDims[id].x, mTileDims[id].y, mTileDims[id].z);
        const uint32_t base = mTileDims[id].w;
        const float spacing = field.header(id).voxelWidth;
        // Power-of-two subdivisions preserve all original tile faces.
        // Bound the fine tag map to 8M entries per object.
        uint32_t n = 1;
        while (n < 32 && coarseWidths[id] > 12.f * spacing * n && volume(dim) * 8ull * n*n*n <= (1u << 23))
            n *= 2;
        const uint32_t perTile = n*n*n;
        const uint3 fine = dim * n;
        const uint32_t first = uint32_t(map.size());
        mDivisions[id] = n;
        mFirstTile[id] = uint32_t(tiles.size());
        mTileDims[id] = uint4(fine, first);
        mWidths[id] = coarseWidths[id] / n;
        // A 4^3 macrocell never straddles a parent tile. Mark all statically
        // empty children up front, including the negative interior.
        const bool macro = mHierarchy && n >= 4;
        map.resize(first + size_t(volume(fine)), macro ? -3 : -1);
        const bool large = mWidths[id] > 6.f * spacing;
        for (uint32_t t = 0; t < volume(dim); ++t)
        {
            int32_t level = tags[base + t];
            uint3 cell(t % dim.x, (t / dim.x) % dim.y, t / (dim.x * dim.y));
            if (level < 0)
            {
                // Static negative interiors absorb rays born inside.
                if (level == -2)
                    for (uint32_t z = 0; z < n; ++z)
                        for (uint32_t y = 0; y < n; ++y)
                        {
                            uint32_t row = first + n*cell.x + fine.x*(n*cell.y + y + fine.y*(n*cell.z + z));
                            std::fill_n(map.begin() + row, n, macro ? -4 : -2);
                        }
                continue;
            }
            const uint32_t index = uint32_t(tiles.size());
            tiles.push_back({float3(cell) * coarseWidths[id], float(level), n, id, t, count});
            for (uint32_t v = 0; v < perTile; v += large ? 1u : 128u)
                jobs.emplace_back(index, v | (large ? 0x80000000u : 0u));
            count += perTile;
        }
        mTileCounts[id] = uint32_t(tiles.size()) - mFirstTile[id];
        logInfo("FCC skipping object {}: {}^3 subcells/tile, {} in-band subcells.", id, n, perTile*mTileCounts[id]);
    }
    metadataBytes += 4ull * (map.size() - tags.size()) + sizeof(FlagTile) * tiles.size() + sizeof(uint2) * count;
    FALCOR_CHECK(metadataBytes + uint64_t(slots) * sizeof(float) <= kBudget,
                 "FCC skip grid exceeds cache budget. Disable FCC skipping or use direct evaluation.");
    auto rw = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
    mTiles = device->createStructuredBuffer(sizeof(int32_t), uint32_t(map.size()), rw, MemoryType::DeviceLocal, map.data());
    mFlagTiles = device->createStructuredBuffer(sizeof(FlagTile), uint32_t(tiles.size()), ResourceBindFlags::ShaderResource,
                                                 MemoryType::DeviceLocal, tiles.data());
    mIntervals = device->createStructuredBuffer(sizeof(uint2), count, rw);
    DefineList defines;
    defines.add("RC_FCC_INTERVALS", "1");
    auto setup = ComputePass::create(device, "RenderPasses/LatticeGPIS/ReCacheSetup.cs.slang", "buildIntervals", defines);
    auto r = setup->getRootVar();
    field.bind(r["gField"]);
    r["gRcWidths"] = coarseWidths;
    r["gRcTiles"] = mFlagTiles;
    r["gRcVoxelWork"] = device->createStructuredBuffer(sizeof(uint2), uint32_t(jobs.size()), ResourceBindFlags::ShaderResource,
                                                       MemoryType::DeviceLocal, jobs.data());
    r["gRcIntervals"] = mIntervals;
    const uint32_t row = std::min(65535u, uint32_t(jobs.size()));
    r["gRcGroupCount"] = uint32_t(jobs.size());
    r["gRcRow"] = row;
    setup->execute(context, uint3(128u * row, (uint32_t(jobs.size()) + row-1) / row, 1));
    mHierarchy = mHierarchy && (mDivisions.x >= 4 || mDivisions.y >= 4);
}

void FCCSparseLayout::flag(RenderContext* context, Buffer* output) const
{
    if (!mFlagPass) return;
    auto r = mFlagPass->getRootVar();
    r["gFlagTiles"] = mFlagTiles;
    r["gIntervals"] = mIntervals;
    r["gTags"] = mTiles;
    if (output)
    {
        r["gFccCache"] = ref<Buffer>(output);
        r["gFccPageMap"] = mPages;
        r["gLayouts"] = mLayouts;
        if (mPieceCache && mPieceCache->hasBounds()) mPieceCache->bindBounds(r);
    }
    for (uint32_t id = 0; id < 2; ++id)
    {
        if (!mTileCounts[id]) continue;
        uint32_t n = mDivisions[id];
        uint32_t count = mTileCounts[id] * n*n*n;
        r["gFirst"] = mFirstTile[id];
        r["gN"] = n;
        r["gDim"] = mTileDims[id];
        r["gCount"] = count;
        if (output)
        {
            r["gFirstLayout"] = mFirstLayout[id];
            r["gPitch"] = mPitch[id];
            r["gWidth"] = mWidths[id];
        }
        // One complete 64-lane group per macrocell when n >= 4.
        uint32_t row = std::min(65535u * (mHierarchy ? 64u : 128u), count);
        r["gRow"] = row;
        mFlagPass->execute(context, uint3(row, (count + row-1) / row, 1));
    }
}
