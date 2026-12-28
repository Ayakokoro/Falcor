#include "ReCacheCommon.slang"

// Static work only. Each group covers a 15^3-cell brick (16^3 mean nodes)
// or one range of cache voxels. Mean nodes on brick boundaries are shared.
uniform uint gRcGroupCount, gRcRow;
uniform uint3 gRcDims, gRcBricks;
uniform uint gRcObject;
uniform float gRcBand, gRcWidthInCells;
RWStructuredBuffer<float4> gRcRecords;

static const float kRcMax = 3.402823466e38f;
groupshared uint sRcMin[3], sRcSlope[3];

uint rcOrderedFloat(float x)
{
    uint u = asuint(x);
    return u ^ ((u & 0x80000000u) != 0 ? 0xffffffffu : 0x80000000u);
}

float rcDecodeFloat(uint u)
{
    return asfloat(u ^ ((u & 0x80000000u) != 0 ? 0x80000000u : 0xffffffffu));
}

uint3 rcSetupCoord(uint idx, uint3 dim)
{
    uint yz = idx / dim.x;
    return uint3(idx % dim.x, yz % dim.y, yz / dim.y);
}

float rcSetupMean(uint id, int3 p)
{
    return id == 0 ? gField.mean0[p] : gField.mean1[p];
}

// The 8 x 4 x 4 footprint allows regular loops even on large bricks.
int3 rcLane(uint lane)
{
    return int3(lane & 7u, (lane >> 3u) & 3u, lane >> 5u);
}

[numthreads(128, 1, 1)]
void reduceBricks(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint idx = group.x + group.y * gRcRow;
    if (idx >= gRcGroupCount) return;
    uint perTile = gRcBricks.x * gRcBricks.y * gRcBricks.z;
    uint3 tile = rcSetupCoord(idx / perTile, gRcDims);
    int3 offset = 15 * int3(rcSetupCoord(idx % perTile, gRcBricks));
    int3 cells = gField.objectCells[gRcObject].xyz;
    // Include all basis nodes of overlapping mean cells. Rounding outward
    // protects both integer-aligned boundaries and filtered texture reads.
    int3 lo = max(0, int3(floor(float3(tile) * gRcWidthInCells - .01f))) + offset;
    int3 hi = min(cells, int3(ceil(float3(tile + 1u) * gRcWidthInCells + .01f)));
    hi = min(hi, lo + 15);
    if (lane < 3u)
    {
        sRcMin[lane] = 0xffffffffu;
        sRcSlope[lane] = 0u;
    }
    float3 lower = kRcMax, slope = 0.f;
    int3 start = lo + rcLane(lane);
    for (int z = start.z; z <= hi.z; z += 4)
    for (int y = start.y; y <= hi.y; y += 4)
    for (int x = start.x; x <= hi.x; x += 8)
    {
        int3 p = int3(x,y,z);
        float3 f = clipNode(int(gRcObject), p).xyz;
        // Both mu and sigma are trilinear on the same underlying grid.
        float b = gRcBand * f.y + 1.e-5f * abs(f.x);
        lower = min(lower, float3(f.x - b, -f.x - b, f.z));
        // Inside a mean cell each partial is a convex combination of
        // four forward differences. A brick includes all of these edges.
        float3 neighbor = float3(rcSetupMean(gRcObject, min(p + int3(1,0,0), hi)),
                                 rcSetupMean(gRcObject, min(p + int3(0,1,0), hi)),
                                 rcSetupMean(gRcObject, min(p + int3(0,0,1), hi)));
        slope = max(slope, abs(neighbor - f.x));
    }
    lower = WaveActiveMin(lower);
    slope = WaveActiveMax(slope);
    GroupMemoryBarrierWithGroupSync();
    if (WaveIsFirstLane())
    {
        [unroll] for (uint i = 0; i < 3; ++i)
        {
            InterlockedMin(sRcMin[i], rcOrderedFloat(lower[i]));
            InterlockedMax(sRcSlope[i], asuint(slope[i]));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u)
    {
        float3 edge = asfloat(uint3(sRcSlope[0], sRcSlope[1], sRcSlope[2]));
        float grad = 1.0001f * length(edge) / gField.clipLevels[gRcObject].w;
        gRcRecords[idx] = float4(rcDecodeFloat(sRcMin[0]), rcDecodeFloat(sRcMin[1]),
                                 rcDecodeFloat(sRcMin[2]), grad);
    }
}

uniform float2 gRcWidths;
StructuredBuffer<RCTile> gRcTiles;
StructuredBuffer<uint2> gRcVoxelWork;
RWStructuredBuffer<uint2> gRcIntervals;

[numthreads(128, 1, 1)]
void buildIntervals(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint idx = group.x + group.y * gRcRow;
    if (idx >= gRcGroupCount) return;
    uint2 task = gRcVoxelWork[idx];
    RCTile tile = gRcTiles[task.x];
    bool large = (task.y & 0x80000000u) != 0;
    uint local = (task.y & 0x7fffffffu) + (large ? 0u : lane);
    bool live = local < tile.n * tile.n * tile.n;
    uint id = tile.objectID;
    float4 object = gField.clipLevels[id];
#ifdef RC_FCC_INTERVALS
    // FCC supplies object-local offsets to avoid losing the low bits of
    // small subcells far from the world origin.
    float3 base = tile.origin / object.w;
#else
    float3 base = (tile.origin - object.xyz) / object.w;
#endif
    float pitch = gRcWidths[id] / (float(tile.n) * object.w);
    float3 cell = float3(rcCoord(local, tile.n));
    int3 cells = gField.objectCells[id].xyz;
    int3 lo = clamp(int3(floor(base + cell * pitch - .01f)), 0, cells);
    int3 hi = clamp(int3(ceil(base + (cell + 1.f) * pitch + .01f)), 0, cells);
    if (!live) hi = -1;
    int3 start = lo + (large ? rcLane(lane) : int3(0));
    int3 step = large ? int3(8,4,4) : int3(1);
    float2 bounds = kRcMax;
    float3 slope = 0.f;
    for (int z = start.z; z <= hi.z; z += step.z)
    for (int y = start.y; y <= hi.y; y += step.y)
    for (int x = start.x; x <= hi.x; x += step.x)
    {
        int3 p = int3(x,y,z);
        float mu = rcSetupMean(id, p);
        bounds = min(bounds, float2(mu, -mu));
        float3 neighbor = float3(rcSetupMean(id, min(p + int3(1,0,0), hi)),
                                 rcSetupMean(id, min(p + int3(0,1,0), hi)),
                                 rcSetupMean(id, min(p + int3(0,0,1), hi)));
        slope = max(slope, abs(neighbor - mu));
    }
    if (large)
    {
        if (lane < 2u) sRcMin[lane] = 0xffffffffu;
        if (lane < 3u) sRcSlope[lane] = 0;
        bounds = WaveActiveMin(bounds);
        slope = WaveActiveMax(slope);
        GroupMemoryBarrierWithGroupSync();
        if (WaveIsFirstLane())
        {
            InterlockedMin(sRcMin[0], rcOrderedFloat(bounds.x));
            InterlockedMin(sRcMin[1], rcOrderedFloat(bounds.y));
            [unroll] for (uint i = 0; i < 3; ++i) InterlockedMax(sRcSlope[i], asuint(slope[i]));
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane != 0u) return;
        bounds = float2(rcDecodeFloat(sRcMin[0]), rcDecodeFloat(sRcMin[1]));
        slope = asfloat(uint3(sRcSlope[0],sRcSlope[1],sRcSlope[2]));
    }
    // Extrema are source R16Float texels so packing these is lossless.
    if (live) gRcIntervals[tile.voxelBase + local] =
        uint2(f32tof16(bounds.x) | (f32tof16(-bounds.y) << 16), asuint(1.0001f * length(slope) / object.w));
}
