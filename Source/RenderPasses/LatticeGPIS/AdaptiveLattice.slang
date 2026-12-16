// Adaptive rejection for single-level, tabulated fields. A candidate spans
// only complete knots within one cell. Root finding still uses the original
// fine cubics and the original flight's Gaussian coefficient stream.
struct Predictor
{
    float4 value, slope;
};

struct AdaptiveKernel
{
    float4 limits;
    Predictor mid2, quarter4, mid4;
};

StructuredBuffer<AdaptiveKernel> gAdaptiveKernels;

int adaptiveKernel(UnifiedFieldCell cell, int objectIndex)
{
    float4 lo, hi;
    cell.channelRange(lo, hi);
    if (lo.z != hi.z || !(lo.y > 0.f)) return -1;
    int id = 2 * objectIndex + int(lo.z != gField.objectParams[objectIndex].x);
    return lo.z == gAdaptiveKernels[id].limits.x ? id : -1;
}

float2 adaptiveUnitJet(float sigma, float dSigma, float fixedSlope, float spacing)
{
    return float2(dSigma, sigma > 0.f ? fixedSlope * (spacing / sigma) : 0.f);
}

// At an interior knot, certifying the value plus and minus one third of the
// fine slope also certifies the value itself. With variable amplitude,
// C = mu + c*mu' + sigma*(W + c*W') + c*sigma'*W for c = +/-spacing/3.
bool adaptiveInterior(UnifiedFieldCell cell, float3 f, float3 step, Predictor predictor,
                      float4 endpoints, float side, float error)
{
    UnifiedFieldSample p = cell.evaluate(f);
    float2 d = p.rayDerivative(step).xy;
    float w = dot(predictor.value, endpoints);
    float dw = dot(predictor.slope, endpoints);
    float value = p.value.x + p.value.y * w;
    float slope = d.x + d.y * w + p.value.y * dw;
    float bound = error * (p.value.y + abs(d.y) / 3.f);
    return side * value > abs(slope) / 3.f + bound + 1.e-6f * (abs(p.value.x) + abs(d.x));
}

bool adaptiveEmpty(int id, int count, int lastKnot, UnifiedFieldCell cell, float3 f, float3 g,
                   float3 step, float spacing, float2 left, float2 right, float4 endpoints)
{
    float side = left.x > 0.f ? 1.f : -1.f;
    float2 a = side * left, b = side * right;
    // Subtracting two separately rounded knot times can give a slightly
    // longer fine interval. Enclose either endpoint's first control handle.
    float handle = spacing * (1.f + 2.4e-7f * float(lastKnot + 1)) / 3.f;
    if (a.x <= max(0.f, -a.y * handle) || b.x <= max(0.f, b.y * handle))
        return false;

    AdaptiveKernel kernel = gAdaptiveKernels[id];
    // Roundoff in knotTime(k) / spacing grows with the source index.
    float pad = 1.e-5f + 1.e-6f * float(lastKnot);
    float3 mid = lerp(f, g, .5f);
#if GPIS_ADAPTIVE_STEPS == 4
    if (count == 4)
    {
        if (!adaptiveInterior(cell, mid, step, kernel.mid4, endpoints, side, kernel.limits.w + pad)) return false;
        if (!adaptiveInterior(cell, lerp(f, g, .25f), step, kernel.quarter4, endpoints, side, kernel.limits.z + pad)) return false;
        // The opposite quarter uses the reflected stencil and reversed slopes.
        float4 reverse = float4(endpoints.z, -endpoints.w, endpoints.x, -endpoints.y);
        return adaptiveInterior(cell, lerp(f, g, .75f), -step, kernel.quarter4, reverse, side, kernel.limits.z + pad);
    }
#endif
    return adaptiveInterior(cell, mid, step, kernel.mid2, endpoints, side, kernel.limits.y + pad);
}

// Two pending right endpoints suffice for a left-first 4 -> 2 -> 1 descent.
// The saved data are the actual field and unit noise jets, never predictions.
struct AdaptivePending
{
    int end2;
    float4 jet2;
#if GPIS_ADAPTIVE_STEPS == 4
    int end4;
    float4 jet4;
#endif

    int choose(UnifiedFlight flight, int nextKnot, float t, float cellEnd)
    {
        if (nextKnot <= end2 || t != flight.knotTime(nextKnot - 1)) return 1;
#if GPIS_ADAPTIVE_STEPS == 4
        if (nextKnot > end4 && flight.knotTime(nextKnot + 3) < cellEnd) return 4;
#endif
        return flight.knotTime(nextKnot + 1) < cellEnd ? 2 : 1;
    }

    bool fetch(int knot, out float4 jet)
    {
#if GPIS_ADAPTIVE_STEPS == 4
        if (knot == end4) { jet = jet4; return true; }
#endif
        jet = jet2;
        return knot == end2;
    }

    [mutating] void save(int count, int knot, float4 jet)
    {
#if GPIS_ADAPTIVE_STEPS == 4
        if (count == 4) { end4 = knot; jet4 = jet; return; }
#endif
        end2 = knot;
        jet2 = jet;
    }
};
