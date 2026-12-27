/*
 * Altered GPU implementation of Chen et al.'s ConvolutionRealization3D
 * and Tungsten's UniformSampler, with the ReCache-GPIS §3.2 corrections.
 *
 * Copyright (c) 2014 Benedikt Bitterli <benedikt.bitterli (at) gmail (dot) com>
 *
 * This software is provided 'as-is', without any express or implied warranty.
 * In no event will the authors be held liable for any damages arising from
 * the use of this software.
 *
 * Permission is granted to anyone to use this software for any purpose,
 * including commercial applications, and to alter it and redistribute
 * it freely, subject to the following restrictions:
 *
 *     1. The origin of this software must not be misrepresented; you
 *        must not claim that you wrote the original software. If you
 *        use this software in a product, an acknowledgment in the
 *        product documentation would be appreciated but is not required.
 *
 *     2. Altered source versions must be plainly marked as such, and
 *        must not be misrepresented as being the original software.
 *
 *     3. This notice may not be removed or altered from any source
 *        distribution.
 */
#include "ReCacheCommon.slang"
#include "ReCacheConvolution.slang"

StructuredBuffer<RCTile> gTiles;
StructuredBuffer<uint2> gChunks;
RWStructuredBuffer<float4> gCorners;
uniform float2 gWidths;
uniform uint gSeed, gChunkCount, gRowWidth;

// Two threads generate the two halves of a cell's ten Gaussian impulses.
// A chunk may need more cells than fit in shared storage. Stream consecutive
// batches without changing any seed or the order of accumulation at a corner.
static const uint kBatch = 128;
groupshared float4 sImpulses[kBatch * kSplats];
groupshared int sLo[3], sHi[3];
groupshared uint sFirst, sLast;

void rcGenerate(int3 cell, uint levelSeed, uint tid)
{
    uint64_t state = rcCellState(cell, levelSeed);
    // Closed-form skip ahead by 25 PCG steps for splats 5..9.
    if (tid >= kBatch) state = state * 0xe70939602637b70dULL + 0xc74a036434497ae9ULL;
    [loop] for (uint k = 0; k < kSplats / 2; ++k)
    {
        sImpulses[tid + 256 * k] = rcImpulse(cell, state);
    }
}

// Neighbor cells are determined by the true support, not the octave cell
// width. For a fine level the support can reach up to two cells away.
float4 rcSplatBatch(float3 p, float invEll, int3 lo, int3 hi, int3 start,
                    int3 dim, int offset, int count)
{
    float4 sum = 0;
    float scale = invEll * invEll;
    [loop] for (int z = lo.z; z <= hi.z; z++)
    {
        [loop] for (int y = lo.y; y <= hi.y; y++)
        {
            int row = dim.x * ((z - start.z) * dim.y + (y - start.y)) - start.x - offset;
            int first = max(0, lo.x + row);
            int last = min(count - 1, hi.x + row);
            [loop] for (int i = first; i <= last; ++i)
            {
                [unroll] for (uint k = 0; k < kSplats; ++k)
                {
                    float4 impulse = sImpulses[i + k * kBatch];
                    sum += rcContribution(impulse, p, scale);
                }
            }
        }
    }
    return sum;
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint block = group.x + group.y * gRowWidth;
    if (block >= gChunkCount) return;
    uint2 chunk = gChunks[block];
    RCTile tile = gTiles[chunk.x];
    uint i = chunk.y + tid;
    uint n = tile.n + 1;
    bool valid = i < n * n * n;
    uint id = tile.objectID;
    float3 objectOrigin = gField.clipLevels[id].xyz;
    float width = gWidths[id];
    // Compute a shared tile face with the same operations in both neighbors.
    float3 local = float3(rcCoord(i, n)) / float(tile.n);
    float3 offset = (round((tile.origin - objectOrigin) / width) + local) * width;
    float2 params = rcParameters(objectOrigin + offset, id);
    float ellMin = gField.objectParams[id].x;
    float ell = max(ellMin, params.y);
    float sigma = valid ? params.x : 0.f;
    uint level;
    float2 weights = rcBlend(ell, ellMin, level);
    if (tid == 0) { sFirst = 0xffffffffu; sLast = 0u; }
    GroupMemoryBarrierWithGroupSync();
    uint first = WaveActiveMin(sigma > 0.f ? level + uint(weights.x == 0.f) : 0xffffffffu);
    uint last = WaveActiveMax(sigma > 0.f ? level + uint(weights.y > 0.f) : 0u);
    if (WaveIsFirstLane()) { InterlockedMin(sFirst, first); InterlockedMax(sLast, last); }
    GroupMemoryBarrierWithGroupSync();
    float4 noise = 0.f;
    [loop] for (uint octave = sFirst; octave <= sLast; ++octave)
    {
        float w = sigma * (octave == level ? weights.x : (octave == level + 1 ? weights.y : 0.f));
        float cellWidth = 2.12132034356f * ellMin * exp2(float(octave));
        float3 p = offset / cellWidth;
        float radius = 2.12132034356f * ell / cellWidth;
        int3 lo = int3(floor(p - radius));
        int3 hi = int3(floor(p + radius));
        if (tid < 3) { sLo[tid] = 0x7fffffff; sHi[tid] = -0x7fffffff; }
        GroupMemoryBarrierWithGroupSync();
        int3 lower = WaveActiveMin(w > 0.f ? lo : int3(0x7fffffff));
        int3 upper = WaveActiveMax(w > 0.f ? hi : int3(-0x7fffffff));
        if (WaveIsFirstLane())
        {
            [unroll] for (uint axis = 0; axis < 3; ++axis)
            {
                InterlockedMin(sLo[axis], lower[axis]);
                InterlockedMax(sHi[axis], upper[axis]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        int3 start = int3(sLo[0], sLo[1], sLo[2]);
        int3 end = int3(sHi[0], sHi[1], sHi[2]);
        GroupMemoryBarrierWithGroupSync();
        if (end.x < start.x) continue;
        int3 dim = end - start + 1;
        int count = dim.x * dim.y * dim.z;
        uint levelSeed = rcLevelSeed(gSeed, id, octave);
        float4 sum = 0.f;
        float invEll = cellWidth / ell;
        [loop] for (int base = 0; base < count; base += int(kBatch))
        {
            uint j = uint(base) + (tid % kBatch);
            if (j < uint(count))
            {
                uint yz = j / uint(dim.x);
                uint3 delta = uint3(j % uint(dim.x), yz % uint(dim.y), yz / uint(dim.y));
                rcGenerate(start + int3(delta), levelSeed, tid);
            }
            GroupMemoryBarrierWithGroupSync();
            if (w > 0.f)
                sum += rcSplatBatch(p, invEll, lo, hi, start, dim, base, min(int(kBatch), count - base));
            GroupMemoryBarrierWithGroupSync();
        }
        // h = (2/pi)^(.75) ell^(-1.5) exp(-q), lambda = 10 / cellWidth^3.
        // Use the same blend weight for value and gradient (§3.2).
        noise += rcNormalize(sum, w, invEll, ell);
    }
    if (valid) gCorners[tile.cornerBase + i] = noise;
}
