// Stationary lattices for the two-level tabulated field modes.
#include "TwoLevelBlend.slang"

// GPU adaptation of Tungsten's TwoLevelLatticeGaussianNoise. Each ray starts
// on the zero knot in both grids. All lengths and ray distances are physical.
LatticeKernel twoLevelKernel()
{
    LatticeKernel k = {};
    k.latticeSpacingInEll = CB.gLatticeSpacingInEll;
    k.stationaryRadius = CB.gStationaryRadius;
    k.stationaryInvVariance = CB.gStationaryInvVariance;
    return k;
}

uint twoLevelSeed(uint seed, int level)
{
    // Hash the level first. Adding consecutive integers would alias the
    // adjacent XOR keys of latticeGaussianPair across stationary layers.
    return seed ^ latticeHash(uint(level) + 0x6d2b79f5u);
}

struct StationaryPiece
{
    int cell;
    float2 left, right; // Unit-field value and derivative per knot interval.

    [mutating] float prepare(float t, float h, uint layerSeed, float2 correction)
    {
        int i = int(floor(t / h));
        if (float(i) * h > t) --i;
        else if (float(i + 1) * h <= t) ++i;
        if (i != cell)
        {
            if (i == cell + 1) left = right;
            else left = stationaryKnot(i, layerSeed, 1.f, correction, twoLevelKernel());
            right = stationaryKnot(i + 1, layerSeed, 1.f, correction, twoLevelKernel());
            cell = i;
        }
        return float(i + 1) * h;
    }

    float coordinate(float t, float h)
    {
        return t >= float(cell + 1) * h ? 1.f : saturate((t - float(cell) * h) / h);
    }

    float2 jet(float t, float h)
    {
        float u = coordinate(t, h);
        float2 j = u == 1.f ? right : latticePolynomialJet(latticeHermite(left, right), u);
        return j * float2(1.f, 1.f / h);
    }
};

struct TwoLevelFlight
{
    uint seed;
    float baseEll;
    int level, birthLevel;
    StationaryPiece low, high;
    float4 birthGains;

    // Project both independent layer jets onto the two observations of the
    // mixture. Orthogonalize against the value row first, removing sigma'
    // exactly. The weights are unit length, so dot(w, dw) is zero.
    [mutating] float condition(TwoLevelBlend b, LatticeProfile p, float2 target)
    {
        LatticeKernel k = twoLevelKernel();
        if (p.sigma == 0.f && p.gradientY.x == 0.f) return 0.f;
        float2 a = stationaryKnot(0, twoLevelSeed(seed, b.level), 1.f, 0.f, k);
        float2 c = stationaryKnot(0, twoLevelSeed(seed, b.level + 1), 1.f, 0.f, k);
        float2 values = float2(a.x, c.x), slopes = float2(a.y, c.y);
        float2 valueGains, slopeGains = 0.f;
        if (p.sigma > 0.f)
        {
            float2 dv = p.gradientY.y * b.dw;
            float2 ds = b.w / (b.ell * k.latticeSpacingInEll);
            float unitTarget = target.x / p.sigma;
            float slopeTarget = (target.y - p.gradientY.x * unitTarget) / p.sigma;
            float variance = dot(dv, dv) / k.stationaryInvVariance.x + dot(ds, ds) / k.stationaryInvVariance.y;
            float gain = (slopeTarget - dot(dv, values) - dot(ds, slopes)) / variance;
            valueGains = b.w * ((unitTarget - dot(b.w, values)) * k.stationaryInvVariance.x) + dv * gain;
            slopeGains = ds * gain;
        }
        else
        {
            // At a zero-amplitude boundary only sigma' * unit is observable.
            valueGains = b.w * ((target.y / p.gradientY.x - dot(b.w, values)) * k.stationaryInvVariance.x);
        }
        birthLevel = b.level;
        birthGains = float4(valueGains.x, slopeGains.x, valueGains.y, slopeGains.y);
        // No corrected coefficient can influence a knot beyond two stencil radii.
        return 2.f * k.stationaryRadius * k.latticeSpacingInEll * b.ell.y;
    }

    float2 correction(int id)
    {
        return id == birthLevel ? birthGains.xy : (id == birthLevel + 1 ? birthGains.zw : float2(0.f));
    }

    [mutating] float prepare(float t, TwoLevelBlend b)
    {
        if (level != b.level)
        {
            // Keep the overlapping stationary piece through a scale change.
            if (level + 1 == b.level) low = high;
            else if (level - 1 == b.level) high = low;
            if (level + 1 != b.level) low.cell = -2;
            if (level - 1 != b.level) high.cell = -2;
            level = b.level;
        }
        float2 h = b.ell * CB.gLatticeSpacingInEll;
        float t1 = high.prepare(t, h.y, twoLevelSeed(seed, level + 1), correction(level + 1));
#ifdef GPIS_WEAVE
        if (b.w.x == 0.f) return t1;
#endif
        float t0 = low.prepare(t, h.x, twoLevelSeed(seed, level), correction(level));
        return min(t0, t1);
    }

    VaryingLatticeSample noiseAt(float t, LatticeProfile p, TwoLevelBlend b)
    {
        float2 h = b.ell * CB.gLatticeSpacingInEll;
        float2 c = high.jet(t, h.y);
#ifdef GPIS_WEAVE
        float2 a = b.w.x == 0.f ? float2(0.f) : low.jet(t, h.x);
#else
        float2 a = low.jet(t, h.x);
#endif
        float2 values = float2(a.x, c.x);
        VaryingLatticeSample n = {};
        n.parameterResponse = float2(dot(b.w, values), p.sigma * dot(b.dw, values));
        n.value = p.sigma * n.parameterResponse.x;
        n.fixedSlope = p.sigma * dot(b.w, float2(a.y, c.y));
        n.slope = n.fixedSlope + dot(p.gradientY, n.parameterResponse);
        return n;
    }

    // The two stationary transverse draws are independent. Combine their
    // variances before drawing the same two isotropic normal components.
    float transverseSD(float t, float sigma, TwoLevelBlend b)
    {
        LatticeKernel k = twoLevelKernel();
        float2 h = b.ell * k.latticeSpacingInEll;
        float a = stationaryTransverseSD(low.coordinate(t, h.x), b.w.x / b.ell.x, k);
        float c = stationaryTransverseSD(high.coordinate(t, h.y), b.w.y / b.ell.y, k);
        return sigma * length(float2(a, c));
    }
};

#ifdef GPIS_WEAVE
// For K_i(x,y) = sigma_i^2 exp(-|D(x-y)|^2/(2 ell_i^2)), the restriction
// to a ray of direction d has length ell_i/|Dd|. Each piece ends at the
// earlier of the two next knots, so the summed interpolant remains cubic.
TwoLevelBlend weaveBlend(float3 direction)
{
    TwoLevelBlend b = {};
    float m = length(weaveMetric() * direction);
    float w = gWeave.dual != 0u ? gWeave.shortVariance : 0.f;
    b.ell = (w > 0.f ? gWeave.ell : float2(gWeave.effectiveEll)) / m;
    b.w = sqrt(float2(w, 1.f - w));
    return b;
}

// Preserve the already realized derivative of each piece along the ray.
// In transformed space the transverse pair is isotropic. D^T maps it back.
float3 weavePieceGradient(StationaryPiece piece, float at, float ellRay, float amplitude, float3 direction, uint seed)
{
    LatticeKernel k = twoLevelKernel();
    float h = ellRay * k.latticeSpacingInEll;
    float3 q = weaveMetric() * direction;
    float m = length(q);
    float axial = amplitude * piece.jet(at, h).y / m;
    float sd = stationaryTransverseSD(piece.coordinate(at, h), amplitude / (ellRay * m), k);
    return weaveMetric() * latticeRawSurfaceGradient(q / m, 0.f, axial, 0.f, sd, seed);
}
#endif

// The width field is trilinear. Along one ray it may exit and re-enter the
// same pair before reaching the other face. Cull with the Bezier controls,
// then find the first exit on either side of the interval.
float2 twoLevelScaleCut(LatticeProfile a, LatticeProfile b, float width, float2 bounds, bool linear)
{
    float x = clamp(a.ell, bounds.x, bounds.y);
    if (linear)
    {
        float border = clamp(b.ell, bounds.x, bounds.y);
        // A constant width rounded one ULP outside the interval can snap
        // to this pair. A cut at the start would never advance that ray.
        if (border != b.ell && x != border)
            return float2(saturate((border - x) / (b.ell - x)), border);
        return float2(1.f, b.ell);
    }
    float2 controls = float2(x, b.ell) + width * float2(a.gradientY.y, -b.gradientY.y) / 3.f;
    float lower = min(b.ell, min(controls.x, controls.y));
    float upper = max(b.ell, max(controls.x, controls.y));
    float2 cut = float2(1.f, b.ell);
    // A trilinear interpolation can oscillate by a few ULPs around an
    // exact scale boundary. Do not re-cut a span whose entire Bezier hull
    // stays within the snapping precision used by twoLevelBlend().
    const float tolerance = 8.f * 1.1920928955078125e-7f;
    if (lower < bounds.x * (1.f - tolerance) || upper > bounds.y * (1.f + tolerance))
    {
        float4 poly = latticeHermite(float2(x, width * a.gradientY.y), float2(b.ell, width * b.gradientY.y));
        [loop] for (int i = 0; i < 2; ++i)
        {
            float4 p = poly;
            p.x -= bounds[i];
            bool inside = true;
            float u;
            float s = i == 0 ? 1.f : -1.f;
            if (latticeFirstDowncrossing(s * p, s * (b.ell - bounds[i]), inside, u) && u > 0.f && u < cut.x)
                cut = float2(u, bounds[i]);
        }
    }
    return cut;
}
