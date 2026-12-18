// The two lobes use independent Gaussian coefficients. The fixed cloud
// can also use independent spacings. Only one final cubic is intersected.
// In the ACF model the two precisions are q * (1 + 2.5 b) and q * (1 - b).
// For a kernel pair the two independent tensors project to separate lengths.
#ifdef GPIS_JOINT
uniform uint gJointRaySpacing;
uniform float4 gJointMaxQ[3];

float2 jointSourceSpacing(float3 direction)
{
    float2 lower = gJointMinLength;
    if (gJointRaySpacing != 0u)
    {
        // For every node and trilinear interpolation, d^T Q d is at
        // most |d|^T (max_nodes |Q|) |d|. The bound is constant over the
        // entire flight, including octree jumps and the birth constraint.
        JointGeometry upper = {};
        upper.shortQ = gJointMaxQ[0];
        upper.longQ = gJointMaxQ[1];
        upper.crossQ = gJointMaxQ[2];
        lower = max(lower, .999f * rsqrt(jointProject(upper, abs(direction))));
    }
    return CB.gLatticeSpacingInEll * lower;
}

float2 jointProfiles(UnifiedFieldSample p, float3 indexDir, bool center, out LatticeProfile a, out LatticeProfile b)
{
    float sn, cs;
    sincos(p.angle.x, sn, cs);
    cs = max(0.f, cs);
    float4 d = p.rayDerivative(indexDir);
    if (center) d.y = 0.f; // the common amplitude is eliminated from the slope row
    float theta = dot(p.angle.yzw, indexDir);
    a.sigma = p.value.y * cs;
    b.sigma = p.value.y * sn;
    a.ell = p.value.z;
    b.ell = p.value.w;
    a.gradientY = float2(cs * d.y - b.sigma * theta, d.z);
    b.gradientY = float2(sn * d.y + a.sigma * theta, d.w);
    return float2(cs, sn);
}
#elif GPIS_FIXED_CLOUD_PAIR
// Interpolate the angle rather than sqrt(w) to keep both amplitude
// derivatives finite when one component vanishes. d is the ray derivative
// of the trilinear parameters, optionally centered for the birth constraint.
float2 cloudPairProfiles(UnifiedFieldSample p, float4 d, out LatticeProfile a, out LatticeProfile b)
{
    float sn, cs;
    sincos(p.value.w, sn, cs);
    cs = max(0.f, cs); // The FP32 representation of pi/2 lies just above pi/2.
    a.sigma = p.value.y * cs;
    b.sigma = p.value.y * sn;
    a.ell = p.value.z;
    b.ell = gField.octreeMaxLength;
    a.gradientY = float2(cs * d.y - b.sigma * d.w, d.z);
    b.gradientY = float2(sn * d.y + a.sigma * d.w, 0.f);
    return float2(cs, sn);
}
#elif GPIS_KERNEL_PAIR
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

#ifdef GPIS_JOINT
    // Source spacing and cubic subdivision are distinct. The denser of
    // the two lattices bounds the width of a piece of the combined field.
    float knotTime(int knot) { return fast.spacing <= slow.spacing ? fast.knotTime(knot) : slow.knotTime(knot); }
    int firstKnotAfter(float t) { return fast.spacing <= slow.spacing ? fast.firstKnotAfter(t) : slow.firstKnotAfter(t); }
#else
    float knotTime(int knot) { return fast.knotTime(knot); }
    int firstKnotAfter(float t) { return fast.firstKnotAfter(t); }
#endif

#if GPIS_CLOUD_PAIR_SPACING == 2
    // The long length is fixed across the whole box. Cache only the
    // conditioned unit process, never the spatially modulated amplitude.
    float2 longTimes, longLeft, longRight;

    [mutating] float2 longUnitJet(float t)
    {
        LatticeProfile unit = {};
        unit.sigma = 1.f;
        unit.ell = gField.octreeMaxLength;
        VaryingLatticeSample sample = slow.sampleProfile(t, unit);
        return float2(sample.value, sample.fixedSlope);
    }

    [mutating] void prepareLong(float t)
    {
        if (t < longTimes.y && t >= longTimes.x) return;
        // A skipped voxel can span several knots. Recompute the integer
        // interval from physical distance, retaining a shared endpoint.
        int next = slow.firstKnotAfter(t);
        float lo = slow.knotTime(next - 1);
        float hi = slow.knotTime(next);
        if (lo == longTimes.y && longTimes.y > longTimes.x) longLeft = longRight;
        else longLeft = longUnitJet(lo);
        longRight = longUnitJet(hi);
        longTimes = float2(lo, hi);
    }

    float2 interpolatedLongJet(float t)
    {
        if (t == longTimes.y) return longRight;
        float width = longTimes.y - longTimes.x;
        float2 scale = float2(1.f, width);
        float4 poly = latticeHermite(longLeft * scale, longRight * scale);
        return latticePolynomialJet(poly, saturate((t - longTimes.x) / width)) / scale;
    }

    // Only needed at a hit. The variance of the interpolant is the squared
    // norm of its interpolated weight row, including cross terms between
    // the two endpoints, which share almost all their coefficients.
    float longUnitVariance(float t)
    {
        float u = saturate((t - longTimes.x) / (longTimes.y - longTimes.x));
        float v = 1.f - u;
        float4 h = float4((1.f + 2.f*u)*v*v, u*v*v*slow.spacing,
                          (1.f + 2.f*v)*u*u, -v*u*u*slow.spacing);
        LatticeProfile unit = {};
        unit.sigma = 1.f;
        unit.ell = gField.octreeMaxLength;
        int radius = int(ceil(slow.radiusInEll * unit.ell / slow.spacing));
        float variance = 0.f;
        float2 right = 0.f;
        [loop] for (int j = 1-radius; j <= radius; ++j)
        {
            float2 left = right;
            right = varyingWeight(float(j)*slow.spacing, slow.spacing, slow.radiusInEll, unit).xy;
            float w = dot(h, float4(left, right));
            variance += w*w;
        }
        return variance;
    }
#endif

    // A reflected flight constrains the *sum*, including the derivative of
    // both local profiles. Both independent coefficient vectors use the same
    // two multipliers from the joint observation Gram matrix.
    [mutating] float condition(UnifiedFieldSample p, float3 indexDir, float2 target)
    {
#ifdef GPIS_JOINT
        target.y -= (p.rayDerivative(indexDir).y / p.value.y) * target.x;
        LatticeProfile a, b;
        jointProfiles(p, indexDir, true, a, b);
#elif GPIS_FIXED_CLOUD_PAIR
        // Center only the common amplitude. Angular drift rotates the two
        // independent rows and must remain in both the Gram and correction.
        float4 d = p.rayDerivative(indexDir);
        if (p.value.y > 0.f)
        {
            target.y -= (d.y / p.value.y) * target.x;
            d.y = 0.f;
        }
        LatticeProfile a, b;
        cloudPairProfiles(p, d, a, b);
#else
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
#endif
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
        return fast.radiusInEll * (max(a.ell, b.ell) + gField.octreeMaxLength) + max(fast.spacing, slow.spacing);
    }

#if !GPIS_FIXED_CLOUD_PAIR && !defined(GPIS_JOINT)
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
#endif

    [mutating] VaryingLatticeSample noiseAt(float t, UnifiedFieldSample p, float3 indexDir)
    {
#ifdef GPIS_JOINT
        LatticeProfile a, b;
        float2 scales = jointProfiles(p, indexDir, false, a, b);
        VaryingLatticeSample x = fast.sampleProfile(t, a);
        VaryingLatticeSample y = slow.sampleProfile(t, b);
#elif GPIS_FIXED_CLOUD_PAIR
        LatticeProfile a, b;
        float2 scales = cloudPairProfiles(p, p.rayDerivative(indexDir), a, b);
        VaryingLatticeSample x = fast.sampleProfile(t, a);
#if GPIS_CLOUD_PAIR_SPACING == 2
        float2 jet = interpolatedLongJet(t);
        VaryingLatticeSample y = {};
        y.value = b.sigma * jet.x;
        y.fixedSlope = b.sigma * jet.y;
        y.dY = b.gradientY.x * jet.x;
        y.slope = y.fixedSlope + y.dY;
        y.parameterResponse = float2(jet.x, 0.f);
        y.variance = b.sigma * b.sigma * longUnitVariance(t);
#else
        VaryingLatticeSample y = slow.sampleProfile(t, b);
#endif
#elif GPIS_KERNEL_PAIR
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
#ifdef GPIS_JOINT
        float2 unit = float2(x.parameterResponse.x, y.parameterResponse.x);
        n.parameterResponse = float2(dot(scales, unit), x.parameterResponse.y);
        n.angleResponse = a.sigma * unit.y - b.sigma * unit.x;
        n.splitResponse = y.parameterResponse.y;
        n.longJet = float2(y.value, y.slope);
        n.longResponse = y.parameterResponse;
        n.longVariance = y.variance;
#elif GPIS_FIXED_CLOUD_PAIR
        // Use the unscaled responses even at zero amplitude, so a one-sided
        // derivative at a voxel face may activate the other component.
        float2 unit = float2(x.parameterResponse.x, y.parameterResponse.x);
        n.parameterResponse = float2(dot(scales, unit), x.parameterResponse.y);
        n.splitResponse = a.sigma * unit.y - b.sigma * unit.x;
        n.transverseVariance = x.variance / (a.ell * a.ell) + y.variance / (b.ell * b.ell);
#elif GPIS_KERNEL_PAIR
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
