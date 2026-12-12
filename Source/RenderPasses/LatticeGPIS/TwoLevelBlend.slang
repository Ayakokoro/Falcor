struct TwoLevelBlend
{
    int level;  // Lower of the two independent lattice levels.
    float2 ell;
    float2 w;
    float2 dw;  // Derivative with respect to the local physical ell.
};

// Evaluate both ends of a piece on the same pair, even at a scale boundary.
TwoLevelBlend twoLevelWeights(float ell, int levelIndex, float2 lengths)
{
    TwoLevelBlend b;
    b.level = levelIndex;
    b.ell = lengths;
#if GPIS_LATTICE_MODE == 1
    // Tungsten's Euclidean normalization of the linear weights.
    float span = b.ell.y - b.ell.x;
    float f = ell >= b.ell.y ? 1.f : saturate((ell - b.ell.x) / span);
    float2 v = float2(1.f - f, f);
    float invNorm = rsqrt(dot(v, v));
    b.w = v * invNorm;
    b.dw = float2(-v.y, v.x) * (invNorm * invNorm * invNorm / span);
#elif GPIS_LATTICE_MODE == 2
    // Match sum(w_i^2 / ell_i^2) = 1 / ell^2 for stationary unit-variance
    // layers. Compute the smaller squared weight without subtracting from 1.
    float x = ell >= b.ell.y ? 0.4f : clamp(b.ell.x / ell, 0.4f, 1.f);
    bool lowIsMinor = x * x <= 0.58f;
    float t = (lowIsMinor ? (x - 0.4f) * (x + 0.4f) : (1.f - x) * (1.f + x)) / 0.84f;
    float dt = (lowIsMinor ? -2.f : 2.f) * x * x / (0.84f * ell);
    float w, dw;
    // sqrt(t) has an infinite slope at zero. Match its value and slope at
    // t=1/256 with a cubic that starts at zero with zero slope. The worst
    // relative error in the stationary gradient variance is below 0.643%.
    if (t < 1.f / 256.f)
    {
        float u = 256.f * t;
        w = (1.f / 16.f) * u * u * (2.5f - 1.5f * u);
        dw = 16.f * u * (5.f - 4.5f * u) * dt;
    }
    else
    {
        w = sqrt(t);
        dw = 0.5f * dt / w;
    }
    float other = sqrt(1.f - w * w);
    float dOther = -w * dw / other;
    b.w = lowIsMinor ? float2(w, other) : float2(other, w);
    b.dw = lowIsMinor ? float2(dw, dOther) : float2(dOther, dw);
#endif
    return b;
}

// At an exact level boundary side < 0 selects the interval below it.
TwoLevelBlend twoLevelBlend(float ell, float baseEll, float side)
{
    const float logBase = 1.3219280948873623f; // log2(2.5)
    float level = log2(ell / baseEll) / logBase;
    float nearest = round(level);
    bool atBoundary = abs(level - nearest) <= 9.53674316e-7f * max(1.f, abs(level));
    int lo = atBoundary ? int(nearest) - (side < 0.f ? 1 : 0) : int(floor(level));
    // Evaluate a shared level identically on either side of the boundary.
    float2 lengths = baseEll * exp2(float2(lo, lo + 1) * logBase);
    if (atBoundary) ell = side < 0.f ? lengths.y : lengths.x;
    return twoLevelWeights(ell, lo, lengths);
}
