// One rate per 4^3 brick of tabulated GPIS cells. Work in voxel units until
// the final store. All differences are taken on the actual decoded textures.
#ifdef MACRO_FIXED_DELTA
#define MACRO_RATES_ONLY
#include "Macrofacet.slang"
#endif
Texture3D<float> gMean, gSigma, gEll;
uniform int4 gSigmaMask, gEllMask;
uniform uint3 gCells, gBricks;
uniform uint gOffset;
uniform float gVoxel;
RWStructuredBuffer<float> gMajorants;
groupshared float3 nodes[125];
groupshared uint peak;

float2 maxEdge(float3 a, float3 b, float3 c, float3 d, float3 e, float3 f, float3 g, float3 h)
{
    return max(max(abs(a.xy-b.xy), abs(c.xy-d.xy)), max(abs(e.xy-f.xy), abs(g.xy-h.xy)));
}

float cellRate(uint idx)
{
    float3 a[8];
    float sigmaMin = 3.4e38f, ellMin = 3.4e38f;
    float muMin = 3.4e38f, sigmaMax = 0.f;
    float lo = 3.4e38f, hi = -3.4e38f;
    [unroll] for (uint k = 0; k < 8; ++k)
    {
        float3 p = nodes[idx + (k & 1u) + 5u*((k>>1)&1u) + 25u*(k>>2)];
        a[k] = p;
        sigmaMin = min(sigmaMin, p.y);
        muMin = min(muMin, p.x);
        sigmaMax = max(sigmaMax, p.y);
        ellMin = min(ellMin, p.z);
        float z = p.x / max(1.e-12f, p.y);
        lo = min(lo, z);
        hi = max(hi, z);
    }
#ifndef MACRO_FIXED_DELTA
    if (muMin / max(sigmaMax, 1.e-12f) > 6.f) return 0.f; // macroCellFloor
    // A clamped amplitude breaks the positive weighted-average argument.
    // In such bricks use the ordinary integration path.
    if (sigmaMin <= 1.001e-12f) return 3.4e38f;
#endif
    // z = mu / sigma is a convex combination of node ratios with weights
    // proportional to sigma. Each trilinear partial is bounded by its four edges.
    float2 x = maxEdge(a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7]);
    float2 y = maxEdge(a[0],a[2],a[1],a[3],a[4],a[6],a[5],a[7]);
    float2 z = maxEdge(a[0],a[4],a[1],a[5],a[2],a[6],a[3],a[7]);
    float2 scale = float2(1.f, max(abs(lo),abs(hi))) / sigmaMin;
    float3 grad = float3(dot(x,scale),dot(y,scale),dot(z,scale));
#ifdef MACRO_FIXED_DELTA
    // Monotonic in the projected drift and 1/ell. Use the worst direction
    // in the entire cell and the smallest corner ratio. The extra 0.3%
    // covers the float CDF approximation and interpolation roundoff.
    float drift = length(grad);
    float u = drift * ellMin / gVoxel;
    return 1.003f * statHazard(lo) * (drift * statCdf(u) + statPdf(u) * gVoxel / ellMin);
#else
    // The integral pass extrapolates linearly from the segment midpoint.
    // A half chord spans at most 0.5 voxel on each axis.
    float zMin = lo - .5001f*(grad.x+grad.y+grad.z) - .0001f;
    if (zMin > 6.f) return 0.f; // same positive-side cutoff as macroSegment()
    if (zMin < -32.f || !isfinite(zMin)) return 3.4e38f;
    // A(u)/ell <= |grad z| + phi(0)/ell. The inverse Mills ratio
    // phi(z)/Phi(z) <= 1-z for z<0 and <= 2 phi(z) otherwise.
    // Pad the bound for the CDF polynomial, its tail switch and subtraction
    // of two float log CDFs (the integral uses |dz| > .02 for that branch).
    float hazard = zMin < 0.f ? 1.f-zMin : .798f*exp(-.5f*zMin*zMin);
    float bound = (length(grad) + .399f*gVoxel/ellMin)*(1.08f*hazard + .0002f);
    return isfinite(bound) ? bound : 3.4e38f;
#endif
}

[numthreads(5,5,5)]
void main(uint3 brick : SV_GroupID, uint3 lane : SV_GroupThreadID, uint tid : SV_GroupIndex)
{
    int3 p = int3(min(brick*4u+lane,gCells));
    nodes[tid] = float3(gMean[p], gSigma[p & gSigmaMask.xyz], gEll[p & gEllMask.xyz]);
    if (tid == 0) peak = 0;
    GroupMemoryBarrierWithGroupSync();
    float rate = 0.f;
    if (all(lane < 4u) && all(brick*4u+lane < gCells))
        rate = cellRate(tid);
    uint largest = WaveActiveMax(asuint(rate));
    if (WaveIsFirstLane()) InterlockedMax(peak,largest);
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        uint i = gOffset + brick.x + gBricks.x*(brick.y+gBricks.y*brick.z);
        float m = asfloat(peak);
#ifdef MACRO_FIXED_DELTA
        gMajorants[i] = m / gVoxel;
#else
        // A very loose majorant can produce arbitrarily many null collisions.
        // Select exact per-cell integration before taking any samples instead.
        gMajorants[i] = m > 4.f || !isfinite(m/gVoxel) ? -1.f : m/gVoxel;
#endif
    }
}
