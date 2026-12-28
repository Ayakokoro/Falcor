// One tag per spatial subcell. Only subcells of statically retained tiles
// are written. Negative sentinels -1/-2 mean exterior/interior. In the
// two-level map -3/-4 also certify that the entire aligned 4^3 macrocell
// shares this sign. The low byte of a positive tag holds the dyadic level.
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
#ifdef RC_FCC_PIECE_BOUNDS
StructuredBuffer<uint4> gFccCubeLayouts;
StructuredBuffer<uint> gFccCubeMap;
StructuredBuffer<float2> gBounds;
#endif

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
#ifdef RC_FCC_PIECE_BOUNDS
    // Cover the closed subcell with whole cubic domains. Skip the extra
    // test on wide subcells, and fall back on any missing padding cube.
    int3 first = int3(floor(a)) + 1, last = int3(ceil(a + w));
    uint4 grid = gFccCubeLayouts[gFirstLayout + level];
    if (any(first > last) || any(last - first > 1) || any(first < 0) || any(uint3(last) >= grid.xyz)) return tag;
    float minG = 3.402823e38f, maxG = -minG;
    [loop] for (int z = first.z; z <= last.z; ++z)
    [loop] for (int y = first.y; y <= last.y; ++y)
    [loop] for (int x = first.x; x <= last.x; ++x)
    {
        uint index = gFccCubeMap[grid.w + x + grid.x * (y + grid.y * z)];
        if (index == 0u) return tag;
        float2 intervalG = gBounds[index-1u];
        minG = min(minG, intervalG.x);
        maxG = max(maxG, intervalG.y);
    }
    // A Cartesian partial of a cubic on either reference tetrahedron is
    // bounded by three times the control range. The expanded nodal hull
    // above covers neighbouring cells touched by coordinate roundoff.
    guardF += 3.f * (guard.x + guard.y + guard.z) * (high - low);
    if (mu.x + minG > guardF) return -1;
    if (mu.y + maxG < -guardF) return -2;
#endif
    return tag;
}
#endif

#ifdef RC_FCC_HIERARCHY
groupshared uint sSigns;
[numthreads(64, 1, 1)]
#else
[numthreads(128, 1, 1)]
#endif
void main(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    uint i = tid.y * gRow + tid.x;
    if (tid.x >= gRow || i >= gCount) return;
    uint batch = gN*gN*gN;
    FlagTile tile = gFlagTiles[gFirst + i / batch];
    uint v = i % batch;
#ifdef RC_FCC_HIERARCHY
    // Both dispatch dimensions and tile strides are multiples of 64 here,
    // so all lanes reach both barriers. A smaller second object can still
    // use the original flat map without a workgroup reduction.
    if (gN >= 4u)
    {
        if (lane == 0u) sSigns = 3u;
        GroupMemoryBarrierWithGroupSync();
        uint3 sub = 4u * fccCoord(v / 64u, uint3(gN / 4u)) + fccCoord(lane, uint3(4u));
        v = sub.x + gN * (sub.y + gN * sub.z);
    }
#endif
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
#ifdef RC_FCC_HIERARCHY
    if (gN >= 4u)
    {
        uint signs = WaveActiveBitAnd(tag == -1 ? 1u : (tag == -2 ? 2u : 0u));
        if (WaveIsFirstLane()) InterlockedAnd(sSigns, signs);
        GroupMemoryBarrierWithGroupSync();
        if (sSigns != 0u) tag -= 2;
    }
#endif
    gTags[dst] = tag;
}
