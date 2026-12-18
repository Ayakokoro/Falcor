// Classify eight adjacent 4^3-cell bricks per group. Each brick includes
// all 5^3 nodes, including shared boundary planes and partial edge bricks.
#ifdef GPIS_JOINT
#include "JointGrid.slang"
#else
Texture3D<float> gMean, gSigma;
#endif
uniform uint3 gCells, gBlockCount;
uniform int4 gSigmaMask;
uniform float gBand;
uniform uint gLeafSize;
RWStructuredBuffer<uint> gSigns;
groupshared uint sSigns;

uint cornerSign(int3 node)
{
#ifdef GPIS_JOINT
    float2 value = jointNode(node).field.xy;
    float mu = value.x, sigma = value.y;
#else
    float mu = gMean[node];
    float sigma = gSigma[node & gSigmaMask.xyz];
#endif
    // Both channels interpolate with the same nonnegative trilinear weights.
    float threshold = gBand * sigma + 1.1e-5f * abs(mu);
    return mu > threshold ? 1u : (mu < -threshold ? 2u : 0u);
}

[numthreads(5, 5, 5)]
void main(uint3 block : SV_GroupID, uint3 local : SV_GroupThreadID, uint tid : SV_GroupIndex)
{
    if (tid == 0) sSigns = 0xffffffu;
    GroupMemoryBarrierWithGroupSync();

    uint signs = 0u;
    [unroll] for (uint i = 0; i < 8; ++i)
    {
        uint3 child = uint3(i & 1u, (i >> 1) & 1u, i >> 2);
        int3 node = int3(min(block * 8u + child * 4u + local, gCells));
        uint signBits = cornerSign(node);
        signs |= signBits << (2u * i);
        signs |= uint(signBits == 0u) << (16u + i);
    }
    uint mask = WaveActiveBitAnd(signs);
    if (WaveIsFirstLane()) InterlockedAnd(sSigns, mask);
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        uint packed = sSigns & 0xffffu;
        // An entirely in-band brick needs no refinement either. Code 3
        // requests the second pass only when corner classifications differ.
        if (gLeafSize == 1u)
        {
            [unroll] for (uint i = 0; i < 8; ++i)
                if ((sSigns & ((3u << (2*i)) | (1u << (16+i)))) == 0u)
                    packed |= 3u << (2*i);
        }
        gSigns[block.x + gBlockCount.x * (block.y + gBlockCount.y * block.z)] = packed;
    }
}

StructuredBuffer<uint4> gMixedBricks;
uniform uint gRowWidth, gBrickCount;
groupshared uint sCells[4];

// One group per mixed brick. Morton order gives each 2^3 child a contiguous
// 16-bit mask. Replicate the last real cell in partial bricks at grid edges.
[numthreads(4, 4, 4)]
void classifyCells(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint index = group.x + gRowWidth * group.y;
    if (index >= gBrickCount) return;
    uint4 target = gMixedBricks[index];
    if (tid < 4) sCells[tid] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint3 local = ((tid >> uint3(0, 1, 2)) & 1u) | ((tid >> uint3(2, 3, 4)) & 2u);
    uint3 lower = min(target.xyz + local, gCells - 1u);
    uint sign = 3u;
    [unroll] for (uint i = 0; i < 8; ++i)
        sign &= cornerSign(int3(lower + ((i >> uint3(0, 1, 2)) & 1u)));
    InterlockedOr(sCells[tid >> 4], sign << (2 * (tid & 15u)));
    GroupMemoryBarrierWithGroupSync();
    if (tid < 4) gSigns[target.w + tid] = sCells[tid];
}
