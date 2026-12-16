#include "OctreeBounds.slang"

#ifdef GPIS_CLIP_BOUNDS
#include "SdfField.slang"
uniform int gLevel;
#else
Texture3D<float> gMean, gSigma, gEll;
StructuredBuffer<uint> gChildMap;
uniform uint4 gTiles;
uniform uint3 gCells;
uniform int4 gSigmaMask, gEllMask;
uniform uint gRowWidth, gCount;
#endif
RWStructuredBuffer<OctreeBounds> gBounds;
uniform float gSpacing, gRadius, gVoxel;

// For W_i = (2/pi)^.25 sqrt(s) exp(-x_i^2) window(x_i), s = spacing / ell,
// bound the L2 norms of W, W_x and -.5 W - x W_x. On each positive lobe
// the squared lattice sum times s is bounded by its integral + s * peak.
// The transition of the compact window contributes at most two strips,
// each containing at most 1 + taper/s taps. See varyingWeight().
float derivativeBound(float sigma, float ellMin, float sigmaSlope, float ellSlope)
{
    float s = gSpacing / ellMin;
    float taper = min(.5f, .5f * gRadius);
    float edge = gRadius - taper;
    float transition = .894f * (1.5f / taper) * exp(-edge * edge) * sqrt(2.f * (taper + s));
    float value = sqrt(1.f + .799f * s);
    float shift = sqrt(1.f + 1.175f * s) + transition;
    float lengthResponse = sqrt(.5f + .725f * s) + gRadius * transition;
    return sigmaSlope * value + (sigma / ellMin) * (shift + ellSlope * lengthResponse);
}

groupshared float3 samples[729]; // 9^3 shared vertices of an 8^3 node
groupshared uint maxima[13];

// Ordered bits also support negative R16F means in an unsigned atomic max.
uint ordered(float x)
{
    uint bits = asuint(x);
    return bits ^ ((bits & 0x80000000u) != 0u ? 0xffffffffu : 0x80000000u);
}

float decodeOrdered(uint x)
{
    return asfloat(x ^ ((x & 0x80000000u) != 0u ? 0x80000000u : 0xffffffffu));
}

[numthreads(256,1,1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
#ifdef GPIS_CLIP_BOUNDS
    int size = gField.clipResolution - 1;
    uint dim = uint(size) / 8u + 1u;
    uint key = group.x + dim * (group.y + dim * (group.z + dim * gLevel));
    int3 block = int3(group) * 8 - (gField.octreeClipOrigins[gLevel].xyz & 7);
    if (any(block >= size)) return; // redundant slot of an aligned clip window
    int3 parentOffset = 0;
    bool transition = gLevel + 1 < gField.clipCount && (any(block <= 0) || any(block + 8 >= size));
    if (transition)
    {
        float4 coarse = gField.clipLevels[gLevel + 1];
        parentOffset = int3(round((gField.clipLevels[gLevel].xyz - coarse.xyz) / coarse.w));
    }
#else
    uint key = group.x + gRowWidth * group.y;
    if (key >= gCount) return;
    uint3 tile = uint3(key % gTiles.x, (key / gTiles.x) % gTiles.y, key / (gTiles.x * gTiles.y));
    key += gTiles.w;
    uint base = gChildMap[key];
    bool collapsed = base == 0xffffffffu;
    if (collapsed && group.z != 0) return;
#endif
    if (tid < 13) maxima[tid] = 0u;
    float4 range = -3.402823466e38f;
    float3 dx = 0.f, dy = 0.f, dz = 0.f;
#ifndef GPIS_CLIP_BOUNDS
    // For a collapsed tile, one group processes all eight octants without
    // ever materializing the children. Otherwise, one group per child.
    [loop] for (uint child = group.z; child < (collapsed ? 8u : group.z + 1u); ++child)
#endif
    {
#ifndef GPIS_CLIP_BOUNDS
        uint3 origin = tile * 16u + 8u * ((child >> uint3(0,1,2)) & 1u);
#endif
        for (uint j = tid; j < 729; j += 256)
        {
#ifdef GPIS_CLIP_BOUNDS
            int3 p = clamp(block + int3(j % 9, (j / 9) % 9, j / 81), 0, size);
            // Use the same one-sided transition values as loadUnifiedCell.
            samples[j] = transition ? clipTransitionNode(gLevel, p, parentOffset).xyz : clipNode(gLevel, p).xyz;
#else
            int3 p = int3(min(origin + uint3(j % 9, (j / 9) % 9, j / 81), gCells));
            samples[j] = float3(gMean[p], gSigma[p & gSigmaMask.xyz], gEll[p & gEllMask.xyz]);
#endif
        }
        GroupMemoryBarrierWithGroupSync();
        // Include all boundary edges. Trilinear partials inside each cell
        // are convex combinations of four differences divided by gVoxel.
        for (uint j = tid; j < 729; j += 256)
        {
            float3 v = samples[j];
            range = max(range, float4(-v.x, v.x, v.y, -v.z));
            if (j % 9 < 8) dx = max(dx, abs(v - samples[j + 1]));
            if ((j / 9) % 9 < 8) dy = max(dy, abs(v - samples[j + 9]));
            if (j < 648) dz = max(dz, abs(v - samples[j + 81]));
        }
        GroupMemoryBarrierWithGroupSync();
    }
    range = WaveActiveMax(range);
    dx = WaveActiveMax(dx);
    dy = WaveActiveMax(dy);
    dz = WaveActiveMax(dz);
    if (WaveIsFirstLane())
    {
        [unroll] for (uint k = 0; k < 4; ++k) InterlockedMax(maxima[k], ordered(range[k]));
        [unroll] for (uint k = 0; k < 3; ++k)
        {
            InterlockedMax(maxima[4+k], asuint(dx[k]));
            InterlockedMax(maxima[7+k], asuint(dy[k]));
            InterlockedMax(maxima[10+k], asuint(dz[k]));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        float3 slope;
        [unroll] for (uint k = 0; k < 3; ++k)
            slope[k] = length(asfloat(uint3(maxima[4+k], maxima[7+k], maxima[10+k]))) / gVoxel;
        OctreeBounds b;
        b.meanMin = -decodeOrdered(maxima[0]);
        b.meanMax = decodeOrdered(maxima[1]);
        b.sigmaMax = decodeOrdered(maxima[2]);
        b.meanSlope = 1.0001f * slope.x;
        b.noiseSlope = 1.0001f * derivativeBound(b.sigmaMax, -decodeOrdered(maxima[3]), slope.y, slope.z);
#ifdef GPIS_CLIP_BOUNDS
        gBounds[key] = b;
#else
        gBounds[collapsed ? key : base + group.z] = b;
#endif
    }
}

#ifndef GPIS_CLIP_BOUNDS
[numthreads(128,1,1)]
void reduceParents(uint3 tid : SV_DispatchThreadID)
{
    uint key = tid.x + gRowWidth * tid.y;
    if (key >= gCount) return;
    uint base = gChildMap[key];
    if (base == 0xffffffffu) return;
    OctreeBounds b = gBounds[base];
    [unroll] for (uint k = 1; k < 8; ++k)
    {
        OctreeBounds c = gBounds[base + k];
        b.meanMin = min(b.meanMin, c.meanMin);
        b.meanMax = max(b.meanMax, c.meanMax);
        b.sigmaMax = max(b.sigmaMax, c.sigmaMax);
        b.meanSlope = max(b.meanSlope, c.meanSlope);
        b.noiseSlope = max(b.noiseSlope, c.noiseSlope);
    }
    gBounds[key] = b;
}
#endif
