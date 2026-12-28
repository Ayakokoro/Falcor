// One tag per spatial subcell. Only subcells of statically retained tiles
// are written. The two negative sentinels have the same meaning as in the
// original map. The low byte of a positive tag holds the dyadic level.
#define FCC_FLAGS 1
#include "FCCRefine.slang"

struct FlagTile
{
    float3 origin;
    float level;
    uint n, id, index, voxelBase;
};
StructuredBuffer<FlagTile> gFlagTiles;
StructuredBuffer<uint2> gIntervals;
RWStructuredBuffer<int> gTags;
uniform uint4 gDim;
uniform uint gFirst, gN, gCount, gRow;

uint3 fccCoord(uint i, uint3 n)
{
    uint yz = i / n.x;
    return uint3(i % n.x, yz % n.y, yz / n.y);
}

#ifdef RC_FCC_CULL
StructuredBuffer<float> gFccCache;
StructuredBuffer<uint4> gLayouts;
uniform uint gFirstLayout;
uniform float gWidth, gPitch;

int fccClassify(int tag, uint level, uint3 cell, uint interval)
{
    // The actual M6 coefficients include every coarser contribution.
    // Each stencil lies in floor(q) + [-1,2]^3, including mirrored cubes.
    // M6 is nonnegative and a partition of unity. Eight corner *values*
    // alone would not bound a cubic inside a tetrahedron.
    float pitch = gPitch * exp2(float(level));
    float w = gWidth / pitch;
    if (w > 16.f) return tag; // Avoid unbounded work for oversized tiles.
    float3 a = float3(cell) * w - float3(1.f - gPitch / pitch, 0, 0);
    float3 guard = 1.e-4f + 2.e-6f * abs(a);
    int3 lo = int3(floor(a - guard)) - 1;
    int3 hi = int3(floor(a + w + guard)) + 2;
    uint4 layout = gLayouts[gFirstLayout + level];
    float low = 3.402823e38f, high = -low;
    [loop] for (int z = lo.z; z <= hi.z; ++z)
    [loop] for (int y = lo.y; y <= hi.y; ++y)
    [loop] for (int x = lo.x + ((lo.x + y + z) & 1); x <= hi.x; x += 2)
    {
        float value = gFccCache[fccPackedIndex(int3(x,y,z),layout)];
        low = min(low, value);
        high = max(high, value);
    }
    float2 mu = float2(f16tof32(interval), f16tof32(interval >> 16));
    float guardF = 2.e-4f * max(abs(low), abs(high)) + 1.e-6f * max(abs(mu.x),abs(mu.y));
    if (mu.x + low > guardF) return -1;
    if (mu.y + high < -guardF) return -2;
    return tag;
}
#endif

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.y * gRow + tid.x;
    if (tid.x >= gRow || i >= gCount) return;
    uint batch = gN*gN*gN;
    FlagTile tile = gFlagTiles[gFirst + i / batch];
    uint v = i % batch;
    uint3 cell = fccCoord(tile.index, gDim.xyz / gN) * gN + fccCoord(v, uint3(gN));
    uint dst = gDim.w + cell.x + gDim.x * (cell.y + gDim.y * cell.z);
    uint2 bounds = gIntervals[tile.voxelBase + v];
    uint level = uint(tile.level);
    int tag = int(level);
#ifdef RC_FCC_ADAPTIVE
    // Positive FP32 slopes sort as uint. Round upward before sharing
    // the low eight bits of the significand with the level index.
    tag |= int(min((bounds.y + 255u) & 0xffffff00u, 0x7f800000u));
#endif
#ifdef RC_FCC_CULL
    tag = fccClassify(tag, level, cell, bounds.x);
#endif
    gTags[dst] = tag;
}
