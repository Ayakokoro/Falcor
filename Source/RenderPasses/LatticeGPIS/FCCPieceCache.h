#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include <vector>

// Immutable cube directory, refreshed M6 polynomials per realization.
class FCCPieceCache
{
public:
    static std::unique_ptr<FCCPieceCache> create(
        Falcor::ref<Falcor::Device> device, Falcor::float2 pitch, Falcor::uint2 levels,
        const std::vector<int32_t>& tags, const std::vector<Falcor::uint4>& layouts,
        const Falcor::uint4* dims, Falcor::float2 widths, const Falcor::float3* size, uint64_t residentBytes, uint32_t pageLog, bool bounds);
    void build(Falcor::RenderContext* context, Falcor::Buffer* coefficients, Falcor::Buffer* pages, Falcor::Buffer* layouts) const;
    void bind(const Falcor::ShaderVar& root) const;
    void bindBounds(const Falcor::ShaderVar& root) const;
    bool hasBounds() const { return mBounds != nullptr; }
    uint64_t bytes() const { return mBytes; }

private:
    Falcor::ref<Falcor::ComputePass> mBuild;
    Falcor::ref<Falcor::Buffer> mCubes, mDirectory, mLayouts, mPieces, mBounds;
    uint64_t mBytes = 0;
};
