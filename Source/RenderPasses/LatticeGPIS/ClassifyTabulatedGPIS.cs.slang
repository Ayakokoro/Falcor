// Classify eight adjacent 4^3-cell bricks per group. Each brick includes
// all 5^3 nodes, including shared boundary planes and partial edge bricks.
Texture3D<float> gMean, gSigma;
uniform uint3 gCells, gBlockCount;
uniform int4 gSigmaMask;
uniform float gBand;
RWStructuredBuffer<uint> gSigns;
groupshared uint sSigns;

[numthreads(5, 5, 5)]
void main(uint3 block : SV_GroupID, uint3 local : SV_GroupThreadID, uint tid : SV_GroupIndex)
{
    if (tid == 0) sSigns = 0xffffu;
    GroupMemoryBarrierWithGroupSync();

    uint signs = 0u;
    [unroll] for (uint i = 0; i < 8; ++i)
    {
        uint3 child = uint3(i & 1u, (i >> 1) & 1u, i >> 2);
        int3 node = int3(min(block * 8u + child * 4u + local, gCells));
        float mu = gMean[node];
        float sigma = gSigma[node & gSigmaMask.xyz];
        // Both mu and sigma interpolate trilinearly. A common strict sign
        // outside the band at every corner holds throughout the brick.
        float threshold = gBand * sigma + 1.1e-5f * abs(mu);
        uint signBits = mu > threshold ? 1u : (mu < -threshold ? 2u : 0u);
        signs |= signBits << (2u * i);
    }
    uint mask = WaveActiveBitAnd(signs);
    if (WaveIsFirstLane()) InterlockedAnd(sSigns, mask);
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0) gSigns[block.x + gBlockCount.x * (block.y + gBlockCount.y * block.z)] = sSigns;
}
