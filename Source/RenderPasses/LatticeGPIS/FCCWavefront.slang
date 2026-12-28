#include "FCCQueue.slang"

struct FCCPath
{
    float4 origin, direction, throughput;
};
struct FCCShadow
{
    float4 origin, direction, contribution;
};
RWStructuredBuffer<FCCPath> gFccPaths;
RWStructuredBuffer<FCCShadow> gFccShadows;
uniform uint gFccBounce;
uniform uint gFccStream;

// At most 10^3 * 8 (one object) or 2 * 7^3 * 8 (two objects) keys.
static const uint kFccMissBin = 8000u;
uint fccRayBin(float3 o, float3 d, float limit)
{
    const uint size = RC_OBJECTS == 1 ? 10u : 7u;
    uint bin = kFccMissBin;
    float nearest = limit;
    bool3 parallel = d == 0.f;
    float3 inv = select(parallel, float3(0.f), rcp(d));
    [unroll] for (uint id = 0u; id < RC_OBJECTS; ++id)
    {
        float4 object = gField.clipLevels[id];
        float3 offset = o - object.xyz;
        float3 extent = gField.validCells[id] * object.w;
        float t, stop;
        if (!fccIntersectBox(offset, extent, parallel, inv, nearest, t, stop)) continue;
        nearest = t;
        uint3 j = min(uint3(saturate((offset + d * t) / extent) * size), uint3(size - 1u));
        uint cell = j.x + size * (j.y + size * (j.z + size * id));
        bin = 8u * cell + uint(d.x < 0.f) + 2u * uint(d.y < 0.f) + 4u * uint(d.z < 0.f);
    }
    return bin;
}

// Index consecutive rays within a wave even for partial 8x8 image tiles.
bool fccDequeue(uint2 thread, uint lane, uint stream, out uint2 pixel)
{
    uint index = 64u * ((thread.y >> 3u) * ((CB.frameDim.x + 7u) >> 3u) + (thread.x >> 3u)) + lane;
    uint count = CB.frameDim.x * CB.frameDim.y;
    pixel = 0u;
    if (index >= gFccQueue[2u * count + stream]) return false;
    uint source = gFccQueue[stream * count + index];
    pixel = uint2(source % CB.frameDim.x, source / CB.frameDim.x);
    return true;
}

// Specialize for occlusion so no root position, normal or BSDF state
// needs to remain live through the shadow traversal.
[numthreads(8,8,1)]
void shadowMain(uint3 thread : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    uint2 pixel;
    if (!fccDequeue(thread.xy, lane, gFccStream, pixel)) return;
    FCCShadow pending = gFccShadows[pixel.y * CB.frameDim.x + pixel.x];
    RCHit unused;
    if (!rcTrace(pending.origin.xyz, pending.direction.xyz, pending.origin.w, true, CB.realizationSeed, unused))
        gOutput[pixel] = float4(gOutput[pixel].xyz + pending.contribution.xyz, 1.f);
}
