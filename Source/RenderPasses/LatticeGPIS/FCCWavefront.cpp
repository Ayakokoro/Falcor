#include "FCCWavefront.h"
#include "Utils/Timing/Profiler.h"

using namespace Falcor;

FCCWavefront::FCCWavefront(ref<Device> device, const DefineList& defines) : mDevice(device)
{
    mShadow = ComputePass::create(device, "RenderPasses/LatticeGPIS/ReCacheTrace.cs.slang", "shadowMain", defines);
    const char* shader = "RenderPasses/LatticeGPIS/FCCQueue.cs.slang";
    mPrefix = ComputePass::create(device, shader, "prefix");
    mScatter = ComputePass::create(device, shader, "scatter");
    mHistogram = device->createStructuredBuffer(sizeof(uint32_t), 2u * 8192u);
}

void FCCWavefront::execute(RenderContext* context, ComputePass* trace, Texture* output, uint32_t scatters)
{
    const uint2 dims(output->getWidth(), output->getHeight());
    const uint32_t count = dims.x * dims.y;
    if (!mRanks || count != mRanks->getElementCount())
    {
        mRanks = mDevice->createStructuredBuffer(sizeof(uint4), count);
        mQueue = mDevice->createStructuredBuffer(sizeof(uint32_t), 2u * count + 2u);
        mPaths = mDevice->createStructuredBuffer(3u * sizeof(float4), count);
        mShadows = mDevice->createStructuredBuffer(3u * sizeof(float4), count);
        logInfo("FCC wavefront: {} pixels, {:.2f} MiB of path state and queues.", count,
                (120. * count + 2 * 8192 * 4 + 8) / (1u << 20));
    }
    auto bind = [&](const ShaderVar& r) {
        r["gFccHistogram"] = mHistogram;
        r["gFccQueue"] = mQueue;
        r["gFccRanks"] = mRanks;
    };
    auto r = trace->getRootVar();
    bind(r);
    r["gFccPaths"] = mPaths;
    r["gFccShadows"] = mShadows;
    auto shadow = shadowVars();
    shadow["gFccQueue"] = mQueue;
    for (const auto& pass : {mPrefix, mScatter})
    {
        bind(pass->getRootVar());
        pass->getRootVar()["gQueueDim"] = dims;
    }
    auto clear = [&]() {
        context->clearUAV(mHistogram->getUAV().get(), uint4(0));
        context->uavBarrier(mHistogram.get());
    };
    // Resolve the pending direct light before continuing the same pixel's path.
    clear();
    {
        FALCOR_PROFILE(context, "FCCCamera");
        r["gFccBounce"] = 0u;
        trace->execute(context, uint3(dims, 1u));
    }
    for (uint32_t bounce = 1; bounce <= scatters; ++bounce)
    {
        context->uavBarrier(mHistogram.get());
        context->uavBarrier(mRanks.get());
        context->uavBarrier(mQueue.get());
        context->uavBarrier(mPaths.get());
        context->uavBarrier(mShadows.get());
        context->uavBarrier(output);
        {
            FALCOR_PROFILE(context, "FCCQueue");
            mPrefix->execute(context, uint3(256u, 2u, 1u));
            context->uavBarrier(mHistogram.get());
            context->uavBarrier(mQueue.get());
            mScatter->execute(context, uint3(dims, 1u));
            context->uavBarrier(mQueue.get());
            context->uavBarrier(mRanks.get());
            context->uavBarrier(mHistogram.get());
            if (bounce < scatters) clear();
        }
        {
            FALCOR_PROFILE(context, "FCCShadow");
            shadow["gFccStream"] = 1u;
            shadow["gFccShadows"] = mShadows;
            mShadow->execute(context, uint3(dims, 1u));
        }
        context->uavBarrier(output);
        context->uavBarrier(mShadows.get());
        {
            FALCOR_PROFILE(context, "FCCContinuation");
            if (bounce == scatters)
            {
                // No BSDF at the depth limit. Only visibility of the
                // environment or emitter is needed after the last scatter.
                shadow["gFccStream"] = 0u;
                shadow["gFccShadows"] = mPaths;
                mShadow->execute(context, uint3(dims, 1u));
            }
            else
            {
                r["gFccBounce"] = bounce;
                trace->execute(context, uint3(dims, 1u));
            }
        }
    }
}
