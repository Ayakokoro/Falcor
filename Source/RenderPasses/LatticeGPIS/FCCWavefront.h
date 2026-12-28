#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"

// Each live pixel owns one continuation and one optional light sample.
// Queue entries are pixel IDs, so reordering never moves the random streams.
class FCCWavefront
{
public:
    FCCWavefront(Falcor::ref<Falcor::Device> device, const Falcor::DefineList& defines);
    Falcor::ShaderVar shadowVars() const { return mShadow->getRootVar(); }
    void execute(Falcor::RenderContext* context, Falcor::ComputePass* trace, Falcor::Texture* output, uint32_t scatters);

private:
    Falcor::ref<Falcor::Device> mDevice;
    Falcor::ref<Falcor::ComputePass> mPrefix, mScatter, mShadow;
    Falcor::ref<Falcor::Buffer> mHistogram, mRanks, mQueue, mPaths, mShadows;
};
