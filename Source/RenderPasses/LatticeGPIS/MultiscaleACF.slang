// Each lobe uses the existing nonstationary convolution and the same physical
// knot times. Only the sum of the two endpoint jets is interpolated.
// In the ACF model the two precisions are q * (1 + 2.5 b) and q * (1 - b).
// For a kernel pair the two independent tensors project to separate lengths.
#if GPIS_KERNEL_PAIR
static const float kPairAmplitude = 0.7071067811865475f;

LatticeProfile pairProfile(UnifiedFieldSample p, float3 indexDir, bool second)
{
    float4 d = p.rayDerivative(indexDir);
    // Mean-only mode suppresses both amplitudes and skips the tensor loads.
    // Its fourth lane is zero, so retain the valid prior length in both profiles.
    bool useSecond = second && p.value.w > 0.f;
    LatticeProfile profile;
    profile.sigma = p.value.y * kPairAmplitude;
    profile.ell = useSecond ? p.value.w : p.value.z;
    profile.gradientY = float2(kPairAmplitude * d.y, useSecond ? d.w : d.z);
    return profile;
}
#else
struct AcfComponent
{
    LatticeProfile profile;
    float amplitudeScale;
    float lengthScale;
    float dLengthDBeta;
};

AcfComponent acfComponent(UnifiedFieldSample p, float3 indexDir, float varianceShare, float rate)
{
    AcfComponent c;
    float4 d = p.rayDerivative(indexDir);
    c.amplitudeScale = sqrt(varianceShare);
    c.lengthScale = rsqrt(1.f + rate * p.value.w);
    c.profile.sigma = p.value.y * c.amplitudeScale;
    c.profile.ell = p.value.z * c.lengthScale;
    c.dLengthDBeta = -.5f * rate * c.profile.ell * c.lengthScale * c.lengthScale;
    c.profile.gradientY = float2(c.amplitudeScale * d.y, c.lengthScale * d.z + c.dLengthDBeta * d.w);
    return c;
}
#endif

struct MultiscaleFlight
{
    UnifiedFlight fast, slow;

    float knotTime(int knot) { return fast.knotTime(knot); }
    int firstKnotAfter(float t) { return fast.firstKnotAfter(t); }

    // A reflected flight constrains the *sum*, including the derivative of
    // both local profiles. Both independent coefficient vectors use the same
    // two multipliers from the joint observation Gram matrix.
    [mutating] float condition(UnifiedFieldSample p, float3 indexDir, float2 target)
    {
#if GPIS_KERNEL_PAIR
        LatticeProfile a = pairProfile(p, indexDir, false);
        LatticeProfile b = pairProfile(p, indexDir, true);
#else
        LatticeProfile a = acfComponent(p, indexDir, 2.f / 7.f, 2.5f).profile;
        LatticeProfile b = acfComponent(p, indexDir, 5.f / 7.f, -1.f).profile;
#endif
        if (p.value.y > 0.f)
        {
            // Center the slope row by the common log-amplitude derivative.
            target.y -= (p.rayDerivative(indexDir).y / p.value.y) * target.x;
            a.gradientY.x = b.gradientY.x = 0.f;
        }
        float2 za, zb;
        float3 ga, gb;
        varyingBirthMoments(a, fast.spacing, fast.radiusInEll, a.gradientY, fast.seed, fast.phase, false, za, ga);
        varyingBirthMoments(b, slow.spacing, slow.radiusInEll, b.gradientY, slow.seed, slow.phase, false, zb, gb);
        float3 gram = ga + gb;
        float2 residual = target - (za + zb);
        float2 gains = 0.f;
        if (gram.x > 0.f)
        {
            float projection = gram.y / gram.x;
            float conditional = gram.z - projection * gram.y;
            if (conditional > 0.f) gains.y = (residual.y - projection * residual.x) / conditional;
            gains.x = residual.x / gram.x - projection * gains.y;
        }
        else if (gram.z > 0.f) gains.y = residual.y / gram.z;
        fast.birth.profile = a;
        slow.birth.profile = b;
        fast.birth.gains = slow.birth.gains = gains;
        fast.birth.active = slow.birth.active = any(gains != 0.f);
        return fast.radiusInEll * (max(a.ell, b.ell) + gField.octreeMaxLength) + fast.spacing;
    }

    float cellSign(UnifiedFieldCell cell, float t, float cellEnd)
    {
        float4 lo, hi;
        cell.channelRange(lo, hi);
        if (lo.x <= 0.f && hi.x >= 0.f) return 0.f;
        float bound = 0.f;
        if (hi.y > 0.f)
        {
            if (any(lo.yzw != hi.yzw)) return 0.f;
            float unused;
            float ell = spatialLengthFromPrecision(hi.z, unused);
#if GPIS_KERNEL_PAIR
            float ell2 = spatialLengthFromPrecision(hi.w, unused);
            // The order of the projected lengths can change with direction.
            if (fast.birth.active && t <= fast.radiusInEll * (max(fast.birth.profile.ell, slow.birth.profile.ell)
                                                               + max(ell, ell2)) + fast.spacing)
                return 0.f;
            float width = min(fast.spacing + 2.4e-7f * cellEnd, max(0.f, cellEnd - t));
            bound = fast.constantParameterNoiseBound(hi.y * kPairAmplitude, ell, width)
                  + slow.constantParameterNoiseBound(hi.y * kPairAmplitude, ell2, width);
#else
            float shortEll = ell * rsqrt(1.f + 2.5f * hi.w);
            float longEll = ell * rsqrt(1.f - hi.w);
            if (slow.birth.active && t <= slow.radiusInEll * (slow.birth.profile.ell + longEll) + slow.spacing)
                return 0.f;
            float width = min(fast.spacing + 2.4e-7f * cellEnd, max(0.f, cellEnd - t));
            bound = fast.constantParameterNoiseBound(hi.y * sqrt(2.f/7.f), shortEll, width)
                  + slow.constantParameterNoiseBound(hi.y * sqrt(5.f/7.f), longEll, width);
#endif
        }
        float margin = 1.e-5f * max(abs(lo.x), abs(hi.x));
        return lo.x > bound + margin ? 1.f : (hi.x < -bound - margin ? -1.f : 0.f);
    }

    [mutating] VaryingLatticeSample noiseAt(float t, UnifiedFieldSample p, float3 indexDir)
    {
#if GPIS_KERNEL_PAIR
        VaryingLatticeSample x = fast.sampleProfile(t, pairProfile(p, indexDir, false));
        VaryingLatticeSample y = slow.sampleProfile(t, pairProfile(p, indexDir, true));
#else
        AcfComponent a = acfComponent(p, indexDir, 2.f/7.f, 2.5f);
        AcfComponent b = acfComponent(p, indexDir, 5.f/7.f, -1.f);
        VaryingLatticeSample x = fast.sampleProfile(t, a.profile);
        VaryingLatticeSample y = slow.sampleProfile(t, b.profile);
#endif
        VaryingLatticeSample n;
        n.value = x.value + y.value;
        n.slope = x.slope + y.slope;
        n.fixedSlope = x.fixedSlope + y.fixedSlope;
        n.dY = x.dY + y.dY;
#if GPIS_KERNEL_PAIR
        // Chain derivatives in (sigma, ell1, ell2) also feed the one-sided
        // face cache and the full spatial derivative at the first crossing.
        n.parameterResponse = float2(kPairAmplitude * (x.parameterResponse.x + y.parameterResponse.x),
                                     x.parameterResponse.y);
        n.splitResponse = y.parameterResponse.y;
#else
        n.parameterResponse = x.parameterResponse * float2(a.amplitudeScale, a.lengthScale)
                            + y.parameterResponse * float2(b.amplitudeScale, b.lengthScale);
        n.splitResponse = x.parameterResponse.y * a.dLengthDBeta + y.parameterResponse.y * b.dLengthDBeta;
#endif
        n.variance = x.variance + y.variance;
        return n;
    }
};
