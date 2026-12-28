#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "TabulatedGPIS.h"
#include "FCCPieceCache.h"
#include <vector>

struct FCCSparseOptions
{
    uint32_t tileSize;
    float band;
    bool cull, adaptive, hierarchy, pieces, pieceBounds;
};

// Tiles choose the tracing pitch. Pages own globally indexed coefficients,
// including all parent sites needed to refine a coarse field onto a fine tile.
class FCCSparseLayout
{
public:
    FCCSparseLayout(Falcor::ref<Falcor::Device> device, Falcor::RenderContext* context, const TabulatedGPIS& field,
                    Falcor::float2 pitch, Falcor::uint2 levels, const FCCSparseOptions& options);
    const FCCPieceCache* pieces() const { return mPieceCache.get(); }
    void buildPieces(Falcor::RenderContext* context, Falcor::Buffer* output) const
    {
        mPieceCache->build(context, output, mPages.get(), mLayouts.get());
    }
    void flag(Falcor::RenderContext* context, Falcor::Buffer* output) const;
    void addDefines(Falcor::DefineList& defines) const;
    void bind(const Falcor::ShaderVar& root) const;
    void generate(Falcor::RenderContext* context, Falcor::ComputePass* pass, Falcor::Buffer* output) const;

    uint32_t slots = 1; // Slot zero supplies zero for unused page padding.
    uint32_t activeTiles = 0, totalTiles = 0;
    uint64_t metadataBytes = 0;

private:
    struct Dispatch
    {
        Falcor::uint4 layout, parent;
        uint32_t id, level, firstPage, pages;
    };
    void prepareSkipping(Falcor::ref<Falcor::Device> device, Falcor::RenderContext* context, const TabulatedGPIS& field,
                         Falcor::float2 pitch, const std::vector<int32_t>& tags);
    Falcor::ref<Falcor::ComputePass> mFlagPass;
    Falcor::ref<Falcor::Buffer> mFlagTiles, mIntervals;
    Falcor::uint2 mFirstTile = {}, mTileCounts = {}, mDivisions = {};
    Falcor::float2 mPitch = {};
    std::unique_ptr<FCCPieceCache> mPieceCache;
    bool mAdaptive = false;
    bool mHierarchy = false;
    uint32_t mPageLog = 2;
    Falcor::uint4 mTileDims[2] = {};
    Falcor::float2 mWidths = {};
    Falcor::uint2 mFirstLayout = {};
    Falcor::ref<Falcor::Buffer> mTiles, mPages, mWork, mLayouts;
    std::vector<Dispatch> mDispatches;
};
