#include "ReCacheCommon.slang"
StructuredBuffer<RCTile> gTiles;
StructuredBuffer<uint2> gChunks;
StructuredBuffer<float4> gCorners;
StructuredBuffer<uint2> gIntervals;
RWStructuredBuffer<uint> gActiveTiles, gActiveVoxels;
uniform uint gChunkCount, gRowWidth;

// Reuse the corner dispatch map. Every tile has at least as many corners as cells.
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint block = group.x + group.y * gRowWidth;
    if (block >= gChunkCount) return;
    uint2 chunk = gChunks[block];
    RCTile tile = gTiles[chunk.x];
    uint i = chunk.y + tid;
    uint n = tile.n;
    if (i >= n * n * n) return;

    uint m = n + 1;
    uint base = tile.cornerBase + rcIndex(rcCoord(i, n), m);
    float lo = 3.402823e38f, hi = -lo;
    [unroll] for (uint j = 0; j < 8; ++j)
    {
        float v = gCorners[base + (j & 1) + ((j >> 1) & 1) * m + (j >> 2) * m * m].x;
        lo = min(lo, v);
        hi = max(hi, v);
    }
    uint packed = gIntervals[tile.voxelBase + i].x;
    float2 mu = float2(f16tof32(packed), f16tof32(packed >> 16));
    // The trilinear noise is a convex combination. Include zero on both boundaries.
    float eps = 2.e-6f * max(abs(lo), abs(hi));
    bool keep = mu.x + lo <= eps && mu.y + hi >= -eps;
    gActiveVoxels[tile.voxelBase + i] = uint(keep);
    bool active = WaveActiveAnyTrue(keep);
    if (active && WaveIsFirstLane()) InterlockedOr(gActiveTiles[chunk.x], 1u);
}
