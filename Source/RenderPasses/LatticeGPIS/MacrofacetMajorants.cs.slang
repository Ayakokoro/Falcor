// Fixed bounds per 4^3 brick of tabulated GPIS cells. Work in voxel units
// until the final store. Use the actual decoded values throughout.
#ifdef MACRO_FIXED_DELTA
#define MACRO_RATES_ONLY
#include "Macrofacet.slang"
#endif
#ifdef GPIS_JOINT
#include "JointGrid.slang"
#else
Texture3D<float> gMean, gSigma, gEll;
#endif
uniform int4 gSigmaMask, gEllMask;
uniform uint3 gCells, gBricks;
uniform uint gOffset;
uniform float gVoxel;
#ifdef GPIS_JOINT
typedef float4 Majorant;
groupshared uint4 peak;
groupshared float angles[125];
#else
typedef float Majorant;
groupshared uint peak;
#endif
RWStructuredBuffer<Majorant> gMajorants;
groupshared float3 nodes[125];

float2 maxEdge(float3 a, float3 b, float3 c, float3 d, float3 e, float3 f, float3 g, float3 h)
{
    return max(max(abs(a.xy-b.xy), abs(c.xy-d.xy)), max(abs(e.xy-f.xy), abs(g.xy-h.xy)));
}

#ifdef GPIS_JOINT
// Fixed upper bound on the subset q = mu/sigma >= lower. H(q) = pdf(q)/cdf(q)
// decreases. For q<0, |q|H(q) <= |lower|H(lower). For q>=0, qH(q) <= 2q pdf(q),
// whose maximum is at q=1. The positive part of a Gaussian is bounded in
// expectation by |drift| + sd/sqrt(2*pi). All distances here are voxel units.
float jointRateBound(float lower, float2 edgeOverSigma, float invEll)
{
    float hazard = statHazard(lower);
    float positive = max(1.f, lower);
    float weighted = max(-lower * hazard, 2.f * positive * statPdf(positive));
    return hazard * (edgeOverSigma.x + .398943f*invEll) + weighted * edgeOverSigma.y;
}
#endif

Majorant cellRate(uint idx)
{
    float3 a[8];
    float sigmaMin = 3.4e38f, ellMin = 3.4e38f;
    float muMin = 3.4e38f, sigmaMax = 0.f;
    float lo = 3.4e38f, hi = -3.4e38f;
#ifdef GPIS_JOINT
    float angleMin = 1.6f, angleMax = -1.6f;
#endif
    [unroll] for (uint k = 0; k < 8; ++k)
    {
        float3 p = nodes[idx + (k & 1u) + 5u*((k>>1)&1u) + 25u*(k>>2)];
        a[k] = p;
#ifdef GPIS_JOINT
        float theta = angles[idx + (k & 1u) + 5u*((k>>1)&1u) + 25u*(k>>2)];
        angleMin = min(angleMin, theta);
        angleMax = max(angleMax, theta);
#endif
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
#ifdef GPIS_JOINT
    // At F=0 the independent amplitude rotation adds grad(theta) grad(theta)^T.
    // Each of its three index-space partials is bounded by the corner range.
    float rotation = (angleMax - angleMin) / gVoxel;
    ellMin = rsqrt(1.f/(ellMin * ellMin) + 3.f*rotation*rotation);
#endif
    float u = drift * ellMin / gVoxel;
    float rate = statHazard(lo) * (drift * statCdf(u) + statPdf(u) * gVoxel / ellMin);
#ifdef GPIS_JOINT
    // A nearly deterministic interior can have a rate five orders of
    // magnitude above the exterior. Keep four constants per 4^3 brick.
    float2 edge = float2(length(float3(x.x, y.x, z.x)), length(float3(x.y, y.y, z.y))) / sigmaMin;
    float invEll = gVoxel / ellMin;
    float4 bounds = float4(jointRateBound(lo, edge, invEll),
                           jointRateBound(max(lo, kJointCuts.x), edge, invEll),
                           jointRateBound(max(lo, kJointCuts.y), edge, invEll),
                           jointRateBound(max(lo, kJointCuts.z), edge, invEll));
    return 1.003f * min(rate, bounds);
#else
    return 1.003f * rate;
#endif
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
#ifdef GPIS_JOINT
    float4 field = jointNode(p).field;
    nodes[tid] = field.xyw;
    angles[tid] = field.z;
#else
    nodes[tid] = float3(gMean[p], gSigma[p & gSigmaMask.xyz], gEll[p & gEllMask.xyz]);
#endif
    if (tid == 0) peak = 0;
    GroupMemoryBarrierWithGroupSync();
    Majorant rate = 0.f;
    if (all(lane < 4u) && all(brick*4u+lane < gCells))
        rate = cellRate(tid);
#ifdef GPIS_JOINT
    uint4 largest = WaveActiveMax(asuint(rate));
    if (WaveIsFirstLane())
    {
        [unroll] for (uint j = 0; j < 4; ++j) InterlockedMax(peak[j], largest[j]);
    }
#else
    uint largest = WaveActiveMax(asuint(rate));
    if (WaveIsFirstLane()) InterlockedMax(peak,largest);
#endif
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        uint i = gOffset + brick.x + gBricks.x*(brick.y+gBricks.y*brick.z);
        Majorant m = asfloat(peak);
#ifdef MACRO_FIXED_DELTA
        gMajorants[i] = m / gVoxel;
#else
        // A very loose majorant can produce arbitrarily many null collisions.
        // Select exact per-cell integration before taking any samples instead.
        gMajorants[i] = m > 4.f || !isfinite(m/gVoxel) ? -1.f : m/gVoxel;
#endif
    }
}
