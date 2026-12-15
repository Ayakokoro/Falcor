// Single-voxel visibility experiment. No scene, integrator or camera sampling.
// Use the same kernel, Hermite crossings and local extinction as Falcor.
#define GPIS_SIGNED_PHASE 1
#define GPIS_LATTICE_MODE 0
#define GPIS_MESH_CLIPMAP 1
#define GPIS_UNIFIED_FIELD 1
#define GPIS_SDF_LOD 1
#define MACRO_VDB 1
static const uint kGPISGroupWidth = 8;
#include "RenderPasses/LatticeGPIS/SdfField.slang"
#include "RenderPasses/LatticeGPIS/Intersection.slang"
#include "RenderPasses/LatticeGPIS/UnifiedGPIS.slang"
#include "RenderPasses/LatticeGPIS/Macrofacet.slang"

struct Experiment
{
    float4 left, right; // mean, sigma, ell, phase
    float distance, radius;
    uint shape; // 0: linear axis chord, 1: two thin bands, 2: also isolate the phases
    uint cuts;
    uint steps;
    uint jitter;
};
uniform Experiment test;
RWStructuredBuffer<float4> samples;

UnifiedFieldSample profileAt(float t)
{
    UnifiedFieldSample p = {};
    p.value = lerp(test.left, test.right, t);
    p.dz = test.right - test.left;
    if (test.shape == 0) return p;

    // Diagnostic extension only. Both the mean and noise amplitude are C1,
    // with a deterministic positive field between the two support intervals.
    float side = t < .5f ? -1.f : 1.f;
    float x = (t - (.5f + .5f * side * test.distance)) / test.radius;
    float v = saturate(1.f - abs(x));
    float b = v*v*(3.f - 2.f*v);
    float db = -6.f*v*(1.f-v)*sign(x)/test.radius;
    p.value.xy = float2(1.f - b, .1f*b);
    p.dz.xy = float2(-db, .1f*db);
    if (test.shape == 2)
    {
        float width = test.distance - 2.f*test.radius;
        float a = saturate(.5f + (t-.5f)/width);
        p.value.w = lerp(test.left.w, test.right.w, a*a*(3.f-2.f*a));
        p.dz.w *= 6.f*a*(1.f-a)/width;
    }
    return p;
}

float2 fieldJet(inout UnifiedFlight flight, float t)
{
    UnifiedFieldSample p = profileAt(t);
    VaryingLatticeSample n = flight.noiseAt(t, p, float3(0.f,0.f,1.f));
    return float2(p.value.x+n.value, p.dz.x+n.slope);
}

void checkPiece(float2 left, float2 right, float t, float end, inout float first)
{
    if (first <= 1.f) return;
    if (left.x <= 0.f)
    {
        first = t;
        return;
    }
    float width = end - t;
    float4 poly = latticeHermite(left*float2(1.f,width), right*float2(1.f,width));
    bool positive = true;
    float root;
    if (latticeFirstDowncrossing(poly, right.x, positive, root))
        first = t + root*width;
}

[numthreads(64,1,1)]
void trace(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    UnifiedFlight flight = {};
    flight.groupIndex = lane;
    flight.cachedPairs = int2(0,-1);
    flight.seed = latticeHash(id.x + 0x6217f057u);
    flight.sharedZ = latticeGaussianPair(0, latticeHash(flight.seed ^ 0x139bfc81u)).x;
    flight.spacing = .16f;
    flight.radiusInEll = 3.f;
    // Center a knot on the split as in the fitter, or jitter the whole lattice.
    flight.phase = test.jitter == 0 ? .125f :
        (float(latticeHash(flight.seed ^ 0xb5297a4du) >> 9) + .5f) / 8388608.f;
    float t = 0.f;
    float2 left = fieldJet(flight, t);
    float startValue = left.x;
    float2 first = 2.f;
    [loop] for (uint i = 0; i < 16 && t < 1.f; ++i)
    {
        float end = min(1.f, flight.knotTime(flight.firstKnotAfter(t)));
        // Optional extra *evaluation* points. No additional Gaussian draws.
        if (test.cuts != 0)
        {
            [unroll] for (int k = 0; k < 6; ++k)
            {
                float c = .5f + (k < 3 ? -.5f : .5f)*test.distance;
                float at = c + float(k%3-1)*test.radius;
                if (at > t) end = min(end,at);
            }
        }
        float2 right = fieldJet(flight,end);
        if (end <= .5f) checkPiece(left,right,t,end,first.x);
        else if (t >= .5f) checkPiece(left,right,t,end,first.y);
        else
        {
            // Split the existing polynomial, without resampling at the split.
            float width = end-t;
            float4 poly = latticeHermite(left*float2(1.f,width),right*float2(1.f,width));
            float2 mid = latticePolynomialJet(poly,(.5f-t)/width)*float2(1.f,1.f/width);
            checkPiece(left,mid,t,.5f,first.x);
            checkPiece(mid,right,.5f,end,first.y);
        }
        t = end;
        left = right;
    }
    samples[id.x] = float4(first,startValue,t < 1.f ? -1.e20f : left.x);
}

[numthreads(64,1,1)]
void extinction(uint3 id : SV_DispatchThreadID)
{
    float width = 1.f / float(test.steps);
    UnifiedFieldSample p = profileAt((float(id.x)+.5f)*width);
    MacroSegment s;
    bool active = macroSegment(p,float3(0.f,0.f,-1.f),1.f,width,s);
    samples[id.x] = float4(active ? s.tau : 0.f,0.f,0.f,0.f);
}
