#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "TabulatedGPIS.h"
#include "FCCSparseLayout.h"
#include <vector>

// Direct and cached tracing use the same filter, origin and node keys.
class FCCField
{
public:
    FCCField(Falcor::ref<Falcor::Device> device, Falcor::RenderContext* context, const TabulatedGPIS& field,
             bool cached, bool compact, const FCCSparseOptions& sparse);
    const FCCSparseLayout* sparse() const { return mSparse.get(); }
    void generate(Falcor::RenderContext* context, const TabulatedGPIS& field, Falcor::ref<Falcor::Sampler> sampler, uint32_t seed);
    void flag(Falcor::RenderContext* context) const { mSparse->flag(context, mCache.get()); }
    void buildPieces(Falcor::RenderContext* context) const { mSparse->buildPieces(context, mCache.get()); }
    void bind(const Falcor::ShaderVar& root) const;
    bool multilevel() const { return mLevels.x > 1 || mLevels.y > 1; }
    Falcor::uint2 levels() const { return mLevels; }
    uint32_t scratchCount() const;
    uint32_t count() const { return mCache ? mCache->getElementCount() : 0u; }

private:
    std::unique_ptr<FCCSparseLayout> mSparse;
    Falcor::float2 mPitch = {};
    Falcor::uint2 mLevels = {};
    std::vector<Falcor::uint4> mLayouts[2];
    Falcor::ref<Falcor::Buffer> mScratch[2];
    Falcor::ref<Falcor::Buffer> mTaps, mCache;
    Falcor::ref<Falcor::ComputePass> mGenerate;
};
