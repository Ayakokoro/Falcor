#ifndef FCC_REFINE_SLANG
#define FCC_REFINE_SLANG

// Adjacent dyadic levels form a partition of squared weights. In the
// stationary SE limit sum(w_m^2 / ell_m^2) = 1 / ell^2. Evaluate at a
// coefficient site, never at the ray parameter (which would raise degree).
float fccLevelWeight(float ell, float levelEll)
{
    float r = levelEll / ell;
    if (r <= .5f || r >= 2.f) return 0.f;
    float q = r < 1.f ? (2.f*r - 1.f) * (2.f*r + 1.f) : (2.f - r) * (2.f + r);
    return sqrt(saturate(q * (1.f / 3.f)));
}

// Coordinates are signed even-sum sites. Each packed pair stores exactly
// one legal x, determined by the parity of y+z. Two sites of padding per
// side suffice on every level, including the shifted coarse origin.
#ifdef RC_FCC_SPARSE
StructuredBuffer<uint> gFccPageMap;
static const uint kFccSide = 1u << RC_FCC_PAGE_LOG;
static const uint kFccSlots = kFccSide * kFccSide * kFccSide / 2;

uint fccPackedIndex(int3 site, uint4 layout)
{
    uint3 p = uint3(site + 2);
    uint3 page = p >> RC_FCC_PAGE_LOG;
    // Unused padding on a page can reach beyond the next level's domain.
    // Slot zero is reserved for these reads, never used by a live stencil.
#if defined(FCC_GENERATING) || defined(FCC_FLAGS)
    if (any(page >= layout.xyz)) return 0;
#endif
    uint base = gFccPageMap[layout.w + page.x + layout.x * (page.y + layout.y * page.z)];
    p &= kFccSide - 1u;
#if defined(FCC_GENERATING) || defined(FCC_FLAGS)
    if (base == 0u) return 0u;
#endif
    return base + ((p.x + kFccSide * (p.y + kFccSide * p.z)) >> 1);
}
#else
uint fccPackedIndex(int3 site, uint4 layout)
{
    uint3 p = uint3(site + 2);
    return layout.w + (p.x >> 1) + layout.x * (p.y + layout.y * p.z);
}

#endif

// Exact centered M6 two-scale mask. In fine coordinates coarser sites
// lie at e_x + 2k. Splitting the six unit segments in halves gives offsets
// e_x + sum_i (bit_i - 1/2) d_i with weight 1/8 per bit pattern (basis.py).
// Gather only terms with even-sum k. There are two cases for the odd-sum
// vector site - e_x, so a fine coefficient takes only 4 or 5 parent reads.
#if defined(RC_FCC_SPARSE) && defined(FCC_GENERATING)
float fccCoarseValue(int3 site, uint4 layout, RWStructuredBuffer<float> parent)
#else
float fccCoarseValue(int3 site, uint4 layout, StructuredBuffer<float> parent)
#endif
{
    int3 q = site - int3(1, 0, 0);
    int3 axis = q & 1;
    int3 base = (q - axis) / 2;
    int odd = (base.x + base.y + base.z) & 1;
    if (all(axis == 1))
    {
        // Cell centre: the four even corners, each with multiplicity two.
        int3 a = int3(odd, 0, 0);
        int3 b = int3(1 - odd, 1, 0);
        int3 c = int3(1 - odd, 0, 1);
        int3 d = int3(odd, 1, 1);
        return .25f * (parent[fccPackedIndex(base + a, layout)] +
                       parent[fccPackedIndex(base + b, layout)] +
                       parent[fccPackedIndex(base + c, layout)] +
                       parent[fccPackedIndex(base + d, layout)]);
    }
    // Edge midpoint: the even endpoint has multiplicity four. The four
    // transverse neighbours of the odd endpoint have multiplicity one.
    int3 center = base + odd * axis;
    int3 crossPoint = base + (1 - odd) * axis;
    int3 u = axis.yzx, v = axis.zxy;
    float ring = parent[fccPackedIndex(crossPoint + u, layout)] +
                 parent[fccPackedIndex(crossPoint - u, layout)] +
                 parent[fccPackedIndex(crossPoint + v, layout)] +
                 parent[fccPackedIndex(crossPoint - v, layout)];
    return .5f * parent[fccPackedIndex(center, layout)] + .125f * ring;
}
#endif
