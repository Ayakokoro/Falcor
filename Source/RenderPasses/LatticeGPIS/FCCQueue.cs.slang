#include "FCCQueue.slang"

uniform uint2 gQueueDim;
static const uint kBinsPerThread = kFccBinCount / 256u;
groupshared uint sFccSums[2][256];

// Dispatch one group per stream. Each thread owns its whole bin interval,
// so no other thread reads the histogram entries it replaces in place.
[numthreads(256, 1, 1)]
void prefix(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint stream = group.y;
    uint first = stream * kFccBinCount + lane * kBinsPerThread;
    uint offsets[kBinsPerThread];
    uint total = 0u;
    [unroll] for (uint i = 0u; i < kBinsPerThread; ++i)
    {
        offsets[i] = total;
        total += gFccHistogram[first + i];
    }

    // Inclusive scan of the 256 local totals in group index order.
    // Alternating rows keep each read phase disjoint from its writes,
    // independent of the wave size and mapping of lanes to waves.
    uint localTotal = total;
    sFccSums[0][lane] = total;
    GroupMemoryBarrierWithGroupSync();
    uint src = 0u;
    [unroll] for (uint stride = 1u; stride < 256u; stride <<= 1u)
    {
        if (lane >= stride) total += sFccSums[src][lane - stride];
        src ^= 1u;
        sFccSums[src][lane] = total;
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 255u) gFccQueue[2u * gQueueDim.x * gQueueDim.y + stream] = total;
    uint base = total - localTotal;
    [unroll] for (uint j = 0u; j < kBinsPerThread; ++j)
        gFccHistogram[first + j] = base + offsets[j];
}

// Atomic ranks are unique within a bin; the prefix scan makes the bins
// disjoint. Reset both records even when this pixel issued no ray.
[numthreads(8, 8, 1)]
void scatter(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gQueueDim)) return;
    uint pixel = tid.y * gQueueDim.x + tid.x;
    uint4 ranks = gFccRanks[pixel];
    gFccRanks[pixel] = uint4(0u);
    if (ranks.x != 0u)
        gFccQueue[gFccHistogram[ranks.x - 1u] + ranks.y] = pixel;
    if (ranks.z != 0u)
    {
        uint n = gQueueDim.x * gQueueDim.y;
        gFccQueue[n + gFccHistogram[kFccBinCount + ranks.z - 1u] + ranks.w] = pixel;
    }
}
