#ifdef GPIS_NODE_STATS
static uint4 nodeWork;
RWTexture2D<uint4> gNodeStats;
#endif
#ifdef GPIS_TRAVERSAL_STATS
// Private to one camera sample, including secondary and shadow flights.
static uint4 traversalWork;
RWTexture2D<uint4> gTraversalStats;
#endif

// One trilinear parameter field with an optional pair of stationary noise levels.
// Decoded channels are mean, amplitude, correlation length (all world units), and cloud weight.
// A multiscale mesh has no cloud and uses the fourth lane for the fitted
// split or the second kernel's projected correlation length. A signed field
// or a fixed two-scale cloud uses this lane for the mixing angle in radians.
struct UnifiedFieldSample
{
    float4 value, dx, dy, dz;
#ifdef GPIS_JOINT
    float4 angle; // mixing angle and its three index-space derivatives
#endif

    float4 rayDerivative(float3 indexDir)
    {
        return dx * indexDir.x + dy * indexDir.y + dz * indexDir.z;
    }

#ifndef GPIS_GRID_ONLY
    LatticeProfile rayProfile(float3 indexDir)
    {
        LatticeProfile p;
        p.sigma = value.y;
        p.ell = value.z;
        // Project both 3D parameter gradients onto the ray. The common lattice
        // routines receive this arclength derivative with a direction factor of 1.
        p.gradientY = rayDerivative(indexDir).yz;
        return p;
    }
#endif
};

#ifdef GPIS_DENSITY_FIRST
#include "DensityFirst.slang"
#endif

struct UnifiedFieldCell
{
    float4 nodes[8];
#ifdef GPIS_JOINT
    float angles[8];
#endif
#ifdef GPIS_LINEAR_PROFILES
    // The two profiles can vary on different axes. Keep their one-sided
    // slopes explicitly, without expanding them into eight copies per cell.
    float3 sigmaAxis, ellAxis;
    float2 profiles, slopes;
#endif

    void channelRange(out float4 lo, out float4 hi)
    {
        lo = hi = nodes[0];
        [unroll] for (int j = 1; j < 8; ++j)
        {
            lo = min(lo, nodes[j]);
            hi = max(hi, nodes[j]);
        }
#ifdef GPIS_LINEAR_PROFILES
        lo.yz = profiles + min(slopes, 0.f);
        hi.yz = profiles + max(slopes, 0.f);
#endif
    }

    UnifiedFieldSample evaluate(float3 f)
    {
        float4 x00 = lerp(nodes[0], nodes[1], f.x);
        float4 x10 = lerp(nodes[2], nodes[3], f.x);
        float4 x01 = lerp(nodes[4], nodes[5], f.x);
        float4 x11 = lerp(nodes[6], nodes[7], f.x);
        float4 xy0 = lerp(x00, x10, f.y), xy1 = lerp(x01, x11, f.y);
        UnifiedFieldSample s;
        s.value = lerp(xy0, xy1, f.z);
        s.dx = lerp(lerp(nodes[1] - nodes[0], nodes[3] - nodes[2], f.y),
                    lerp(nodes[5] - nodes[4], nodes[7] - nodes[6], f.y), f.z);
        s.dy = lerp(x10 - x00, x11 - x01, f.z);
        s.dz = xy1 - xy0;
#ifdef GPIS_JOINT
        float4 a = float4(angles[0], angles[2], angles[4], angles[6]);
        float4 b = float4(angles[1], angles[3], angles[5], angles[7]);
        float4 x = lerp(a, b, f.x);
        float2 xy = lerp(x.xz, x.yw, f.y);
        float4 diff = b - a;
        s.angle = float4(lerp(xy.x, xy.y, f.z),
                         lerp(lerp(diff.x, diff.y, f.y), lerp(diff.z, diff.w, f.y), f.z),
                         lerp(x.y - x.x, x.w - x.z, f.z), xy.y - xy.x);
        // Interpolate the two precisions before projecting them into lengths.
        // d^T Q d is linear in the six independent entries of Q.
        float2 ell = rsqrt(max(s.value.zw, 1.e-30f));
        float2 dEll = -.5f * ell * ell * ell;
        s.value.zw = ell;
        s.dx.zw *= dEll;
        s.dy.zw *= dEll;
        s.dz.zw *= dEll;
#endif
#ifdef GPIS_LINEAR_PROFILES
        s.value.yz = profiles + float2(dot(sigmaAxis, f), dot(ellAxis, f)) * slopes;
        s.dx.yz = float2(sigmaAxis.x, ellAxis.x) * slopes;
        s.dy.yz = float2(sigmaAxis.y, ellAxis.y) * slopes;
        s.dz.yz = float2(sigmaAxis.z, ellAxis.z) * slopes;
#endif
#if GPIS_GRADIENT_MOMENTS && GPIS_SPATIAL_FIT
        if (gField.spatialEnabled != 0u)
        {
            // Decode after interpolation. Both the lattice and the face cache
            // consume ell and its one-sided derivatives in this cell.
            float derivative;
            s.value.z = spatialLengthFromPrecision(s.value.z, derivative);
            s.dx.z *= derivative;
            s.dy.z *= derivative;
            s.dz.z *= derivative;
#if GPIS_KERNEL_PAIR
            s.value.w = spatialLengthFromPrecision(s.value.w, derivative);
            s.dx.w *= derivative;
            s.dy.w *= derivative;
            s.dz.w *= derivative;
#endif
        }
#endif
#ifdef GPIS_DENSITY_FIRST
        return decodeDensity(s);
#else
        return s;
#endif
    }
};

UnifiedFieldCell loadUnifiedCell(ClipRayGrid grid, bool secondComponent = false)
{
#ifdef GPIS_JOINT
    UnifiedFieldCell cell;
    [unroll] for (int j = 0; j < 8; ++j)
    {
        JointGeometry p = jointNode(grid.cell + jointCorner(j));
        cell.nodes[j] = float4(p.field.xy, jointProject(p, grid.indexDir * grid.voxelWidth));
        cell.angles[j] = p.field.z;
    }
#elif defined(GPIS_LINEAR_PROFILES)
    UnifiedFieldCell cell;
    int id = grid.level;
    int3 s = -gField.sigmaMask[id].xyz;
    int3 e = -gField.ellMask[id].xyz;
    int3 a = grid.cell * s, b = grid.cell * e;
    cell.sigmaAxis = float3(s);
    cell.ellAxis = float3(e);
    cell.profiles = id == 0 ? float2(gField.sigma0[a], gField.ell0[b]) : float2(gField.sigma1[a], gField.ell1[b]);
    float2 next = id == 0 ? float2(gField.sigma0[a+s], gField.ell0[b+e]) : float2(gField.sigma1[a+s], gField.ell1[b+e]);
    cell.slopes = next - cell.profiles;
    [unroll] for (int j = 0; j < 8; ++j)
    {
        int3 node = grid.cell + int3(j & 1, (j >> 1) & 1, j >> 2);
        cell.nodes[j] = float4(id == 0 ? gField.mean0[node] : gField.mean1[node], 0.f, 0.f, 0.f);
    }
#else
    bool transition = !GPIS_NATIVE_GRID && grid.level < gField.clipCount - 1 &&
                      (any(grid.cell == 0) || any(grid.cell == gField.clipResolution - 2));
    int3 parentOffset = 0;
    if (transition)
    {
        float4 coarse = gField.clipLevels[grid.level + 1];
        parentOffset = int3(round((gField.clipLevels[grid.level].xyz - coarse.xyz) / coarse.w));
    }
    UnifiedFieldCell cell;
    [unroll] for (int j = 0; j < 8; ++j)
    {
        int3 node = grid.cell + int3(j & 1, (j >> 1) & 1, j >> 2);
        cell.nodes[j] = transition ? clipTransitionNode(grid.level, node, parentOffset)
                                   : clipNode(grid.level, node, secondComponent);
#if GPIS_SPATIAL_FIT
        if (gField.spatialEnabled != 0u)
        {
#if GPIS_GRADIENT_MOMENTS
            // d^T Q d is linear in Q, so trilinear interpolation agrees with
            // the full precision tensor used by the conditioned hit gradient.
            SpatialPrecision precision = loadSpatialPrecision(node, secondComponent);
            cell.nodes[j].z = projectSpatialPrecision(precision, grid.indexDir * grid.voxelWidth);
#if GPIS_KERNEL_PAIR
            SpatialPrecision second = gField.secondPrecision[spatialNodeIndex(node)];
            cell.nodes[j].w = projectSpatialPrecision(second, grid.indexDir * grid.voxelWidth);
#elif GPIS_MULTISCALE_ACF
            cell.nodes[j].w = precision.diagonal.w;
#endif
#else
            cell.nodes[j].z = spatialRayLength(node, grid.indexDir * grid.voxelWidth);
#endif
        }
#endif
    }
#endif
    return cell;
}

#ifndef GPIS_GRID_ONLY
#if GPIS_LATTICE_MODE
#include "TwoLevelLattice.slang"
#else
// Each thread owns a column in these rings. Specialize the allocation per pass
// so smaller windows leave more group memory for concurrent workgroups.
#ifndef GPIS_LATTICE_PAIR_CAPACITY
#define GPIS_LATTICE_PAIR_CAPACITY 16
#endif
static const uint kUnifiedGroupSize = kGPISGroupWidth * kGPISGroupWidth;
#if GPIS_MULTISCALE_ACF
// Two independent rings. Cap the combined allocation at 32 KiB per group.
#if GPIS_LATTICE_PAIR_CAPACITY > 32
static const int kUnifiedPairCapacity = 32;
#else
static const int kUnifiedPairCapacity = GPIS_LATTICE_PAIR_CAPACITY;
#endif
static const uint kUnifiedColumns = 2 * kUnifiedGroupSize;
#else
static const int kUnifiedPairCapacity = GPIS_LATTICE_PAIR_CAPACITY;
static const uint kUnifiedColumns = kUnifiedGroupSize;
#endif
groupshared float gUnifiedPairX[kUnifiedPairCapacity * kUnifiedColumns];
groupshared float gUnifiedPairY[kUnifiedPairCapacity * kUnifiedColumns];

struct UnifiedFlight
{
    uint seed;
    float spacing, radiusInEll, phase;
    VaryingBirth birth;
#if GPIS_SIGNED_PHASE
    float sharedZ; // One independent Gaussian for the entire flight, including skipped regions.

    // Condition the local coefficients and the shared scalar together on
    // the reflected ray's starting value and axial derivative. The two
    // observations are rows of [sigma*cos(phi)*W, sigma*sin(phi)] and its
    // derivative, where W denotes the local lattice weights.
    [mutating] void conditionSigned(UnifiedFieldSample p, float3 indexDir, float2 target)
    {
        float sn, cs;
        sincos(p.value.w, sn, cs);
        float4 d = p.rayDerivative(indexDir);
        // Remove sigma'/sigma times the first row from the second before
        // computing the Gram matrix, preserving the angle's derivative.
        float sigma = p.value.y;
        if (sigma > 0.f)
        {
            target.y -= (d.y / sigma) * target.x;
            d.y = 0.f;
        }
        LatticeProfile local;
        local.sigma = sigma * cs;
        local.ell = p.value.z;
        local.gradientY = float2(d.y * cs - sigma * sn * d.w, d.z);
        float2 sharedRow = float2(sigma * sn, d.y * sn + sigma * cs * d.w);
        float2 prior;
        float3 gram;
        varyingBirthMoments(local, spacing, radiusInEll, local.gradientY, seed, phase, false, prior, gram);
        gram += sharedRow.xxy * sharedRow.xyy;
        float2 residual = target - (prior + sharedRow * sharedZ);
        float2 gains = 0.f;
        if (gram.x > 0.f)
        {
            float projection = gram.y / gram.x;
            float conditional = gram.z - projection * gram.y;
            if (conditional > 0.f) gains.y = (residual.y - projection * residual.x) / conditional;
            gains.x = residual.x / gram.x - projection * gains.y;
        }
        else if (gram.z > 0.f) gains.y = residual.y / gram.z;
        birth.profile = local;
        birth.gains = gains;
        birth.active = any(gains != 0.f);
        sharedZ += dot(sharedRow, gains);
    }
#endif
    uint groupIndex;
    int2 cachedPairs; // Inclusive bounds for this flight's seed, phase and birth condition.

    float segmentSpacing()
    {
#ifdef GPIS_KNOT_SUBDIVISIONS
        // Only the interpolation segments get shorter. Keep t / spacing
        // in the convolution and birth constraint in original source units.
        return spacing / float(GPIS_KNOT_SUBDIVISIONS);
#else
        return spacing;
#endif
    }

    float knotTime(int knot)
    {
#ifdef GPIS_KNOT_SUBDIVISIONS
        return (float(knot) + phase * float(GPIS_KNOT_SUBDIVISIONS)) * segmentSpacing();
#else
        return (float(knot) + phase) * segmentSpacing();
#endif
    }

    int firstKnotAfter(float t)
    {
        // A clipped segment can begin between knots. Resolve rounding at a
        // coincident face with exactly the same arithmetic used for its end.
#ifdef GPIS_KNOT_SUBDIVISIONS
        int knot = int(floor(t / segmentSpacing() - phase * float(GPIS_KNOT_SUBDIVISIONS)));
#else
        int knot = int(floor(t / segmentSpacing() - phase));
#endif
        if (knotTime(knot) > t) --knot;
        else if (knotTime(knot + 1) <= t) ++knot;
        return knot + 1;
    }

    uint pairSlot(int pair)
    {
        return (uint(pair) & uint(kUnifiedPairCapacity - 1)) * kUnifiedColumns + groupIndex;
    }

    void cachePair(int pair)
    {
        float2 z = varyingCoefficientPair(pair, spacing, radiusInEll, 1.f, seed, birth, phase);
        uint slot = pairSlot(pair);
        gUnifiedPairX[slot] = z.x;
        gUnifiedPairY[slot] = z.y;
    }

    // For fixed local sigma and ell, bound every endpoint jet without drawing
    // its coefficients. Box-Muller coefficients have magnitude < 6.2. A sum
    // of samples of a nonnegative unimodal function is at most its maximum
    // plus its integral divided by the sample spacing.
    float constantParameterNoiseBound(float sigma, float ell, float width)
    {
        float s = spacing / ell;
        float taper = min(0.5f, 0.5f * radiusInEll);
        float edge = radiusInEll - taper;
        float value = 1.f + 1.773f / s; // exp(-x*x), normalized x = distance/ell
        // 2*abs(x)*exp(-x*x) has two lobes of integral 1 and maximum < 1.
        // Each taper interval contains at most 1+taper/s samples, with
        // |window'| <= 1.5/taper and exp(-x*x) <= exp(-edge*edge).
        float slope = 2.f + 2.f / s + 3.f * exp(-edge * edge) * (1.f / taper + 1.f / s);
        // Bound endpoint values and the two interior cubic Bezier controls.
        return 6.2f * sigma * 0.9f * sqrt(s) * (value + (width / (3.f * ell)) * slope);
    }

    float cellSign(UnifiedFieldCell cell, float t, float cellEnd)
    {
        float4 lo, hi;
        cell.channelRange(lo, hi);
#ifdef GPIS_KNOT_SUBDIVISIONS
        // The constant-parameter bound below does not apply to a cache
        // interval whose endpoints may be outside the current voxel.
        if (hi.y > 0.f) return 0.f;
#endif
#ifdef GPIS_DENSITY_FIRST
        // A mixed cell is nonlinear. The nodal GPIS sign test applies only
        // to cells whose density is everywhere below the vacuum threshold.
        if (hi.y * gFogProfile.z > kDensityVacuumTarget && gFogProfile.x > 0.f) return 0.f;
        lo = densityBackground(lo.x);
        hi = densityBackground(hi.x);
#endif
        if (lo.x <= 0.f && hi.x >= 0.f) return 0.f;
        float bound = 0.f;
        if (hi.y > 0.f)
        {
            // Reject varying parameters before decoding the raw projected
            // precision. Only a constant kernel admits the bound below.
            if (any(lo.yz != hi.yz)) return 0.f;
#if GPIS_SIGNED_PHASE
            if (lo.w != hi.w) return 0.f;
#endif
            float ell = hi.z;
#if GPIS_GRADIENT_MOMENTS && GPIS_SPATIAL_FIT
            if (gField.spatialEnabled != 0u)
            {
                float unused;
                ell = spatialLengthFromPrecision(hi.z, unused);
            }
#endif
            // Coefficients corrected at birth are confined to its finite
            // support. Both endpoints of every later piece must miss it.
            if (birth.active && t <= radiusInEll * (birth.profile.ell + ell) + spacing) return 0.f;
            // Allow for rounding the phase addition and multiplication at both endpoints.
            float knotWidthBound = spacing + 2.4e-7f * cellEnd;
            bound = constantParameterNoiseBound(hi.y, ell, min(knotWidthBound, max(0.f, cellEnd - t)));
#if GPIS_SIGNED_PHASE
            // The shared coefficient can be conditioned even far from birth.
            bound = abs(cos(hi.w)) * bound + abs(hi.y * sin(hi.w) * sharedZ);
#endif
        }
        float margin = 1.e-5f * max(abs(lo.x), abs(hi.x));
        if (lo.x > bound + margin) return 1.f;
        if (hi.x < -bound - margin) return -1.f;
        return 0.f;
    }

    [mutating] VaryingLatticeSample sampleProfile(float t, LatticeProfile profile)
    {
#ifdef GPIS_TRAVERSAL_STATS
        traversalWork.y++;
#endif
        float grid = t / spacing - phase;
        int2 range = varyingPairRange(grid, radiusInEll * profile.ell / spacing);
        if (range.y - range.x >= kUnifiedPairCapacity)
        {
            cachedPairs = int2(0, -1);
            return varyingSample(t, spacing, radiusInEll, 1.f, profile, seed, birth, phase);
        }

        // Fill both ends of the difference: varying ell can grow the support in either direction.
        int leftEnd = min(range.y, cachedPairs.x - 1);
        [loop] for (int pair = range.x; pair <= leftEnd; ++pair) cachePair(pair);
        [loop] for (int pair = max(range.x, cachedPairs.y + 1); pair <= range.y; ++pair) cachePair(pair);
        cachedPairs = range;

        float4 sum = 0.f;
        float variance = 0.f;
        [loop] for (int pair = range.x; pair <= range.y; ++pair)
        {
            uint slot = pairSlot(pair);
            float2 z = float2(gUnifiedPairX[slot], gUnifiedPairY[slot]);
            accumulateVaryingPair(pair, z, grid, spacing, radiusInEll, profile, sum, variance);
        }
        return finishVaryingSample(sum, variance, 1.f, profile);
    }

#ifdef GPIS_KNOT_SUBDIVISIONS
    // Two samples of the unit-amplitude convolution [W, W_t, W_ell, ell].
    // They share the Gaussian coefficients and birth correction of this
    // flight. They remain valid across voxel faces and octree jumps.
    float2 jetTimes;
    float4 jetRight, jetPolynomial;
    float2 jetResponse;

    [mutating] float4 unitJet(float t, ClipRayGrid grid)
    {
        // At most one axis varies, as checked by TabulatedGPIS on load.
        int id = grid.level;
        int3 axis = -gField.ellMask[id].xyz;
        float3 p = clamp(grid.p + (t - grid.begin) * grid.indexDir, 0.f, float3(clipCellCount(id)));
        int3 cell = min(int3(p), clipCellCount(id) - 1);
        int3 a = cell * axis;
        int3 b = a + axis;
        float l = id == 0 ? gField.ell0[a] : gField.ell1[a];
        float r = id == 0 ? gField.ell0[b] : gField.ell1[b];
        LatticeProfile profile = {};
        profile.ell = lerp(l, r, dot(p - float3(cell), float3(axis)));
        profile.sigma = 1.f;
        VaryingLatticeSample n = sampleProfile(t, profile);
        return float4(n.value, n.fixedSlope, n.parameterResponse.y, profile.ell);
    }

    [mutating] void prepareJets(float t, ClipRayGrid grid)
    {
        if (t < jetTimes.y) return;
        int i = firstKnotAfter(t);
        float start = max(0.f, knotTime(i-1));
        float end = min(grid.end, knotTime(i));
        float4 jetLeft;
        if (start == jetTimes.y && jetTimes.y > jetTimes.x) jetLeft = jetRight;
        else jetLeft = unitJet(start, grid);
        jetRight = unitJet(end, grid);
        jetTimes = float2(start, end);

        // Approximate W(t,ell) by P(u) + (ell-ell_R)*D(u), where D linearly
        // interpolates W_ell. Solve once for the cubic P matching W and
        // W_t at both knots. This preserves both one-sided ray derivatives
        // when the actual length or amplitude profile bends at a voxel face.
        float width = end - start;
        float de = jetRight.w - jetLeft.w;
        jetResponse = float2(jetLeft.z, jetRight.z - jetLeft.z);
        jetPolynomial = latticeHermite(float2(jetLeft.x, width * jetLeft.y) + de * jetResponse,
                                       float2(jetRight.x, width * jetRight.y));
    }

    float2 cachedFieldJet(float t, UnifiedFieldSample p, float3 indexDir)
    {
        float width = jetTimes.y - jetTimes.x;
        float u = saturate((t - jetTimes.x) / width);
        float2 response = float2(jetResponse.x + u * jetResponse.y, jetResponse.y);
        float2 unit = latticePolynomialJet(jetPolynomial, u) + (p.value.z - jetRight.w) * response;
        float3 d = p.rayDerivative(indexDir).xyz;
        return float2(p.value.x + p.value.y * unit.x,
                      d.x + d.y * unit.x + p.value.y * (unit.y / width + d.z * response.x));
    }
#endif

    [mutating] VaryingLatticeSample noiseAt(float t, UnifiedFieldSample p, float3 indexDir)
    {
#if GPIS_SIGNED_PHASE
        // Mix before Hermite interpolation, so even a varying angle still
        // gives one cubic per interval. Keep partials for the face cache
        // and hit gradient, including the deterministic phase drift.
        VaryingLatticeSample n = sampleProfile(t, p.rayProfile(indexDir));
        float sn, cs;
        sincos(p.value.w, sn, cs);
        float4 d = p.rayDerivative(indexDir);
        n.splitResponse = -sn * n.value + cs * p.value.y * sharedZ;
        n.value = cs * n.value + sn * p.value.y * sharedZ;
        n.fixedSlope *= cs;
        n.parameterResponse = cs * n.parameterResponse + float2(sn * sharedZ, 0.f);
        n.dY = dot(n.parameterResponse, d.yz) + n.splitResponse * d.w;
        n.slope = n.fixedSlope + n.dY;
        // Only the local Gaussian contributes random transverse slopes.
        n.variance *= cs * cs;
        return n;
#else
        return sampleProfile(t, p.rayProfile(indexDir));
#endif
    }
};

#ifdef GPIS_ADAPTIVE_STEPS
#include "AdaptiveLattice.slang"
#endif
#if GPIS_MULTISCALE_ACF
#include "MultiscaleACF.slang"
#endif
#endif

#endif // !GPIS_GRID_ONLY

// Find the leaf containing the current DDA cell, in integer units of the
// active level. Its exit is capped at the next LOD boundary.
float unifiedOctreeRegion(ClipRayGrid grid, out float regionEnd)
{
#if GPIS_TABULATED
    // Each object has a local rectangular cache over its own tree. Entries
    // point to a uniform ancestor or to 8- and 4-cell nodes. Mixed 4^3
    // bricks store both finer levels in a packed Morton mask.
    const int leafShift = 2;
    int3 clipOrigin = 0;
    int3 cell = grid.cell;
    int4 tiles = gField.objectTiles[grid.level];
    int3 tile = cell >> 4;
    uint entry = gField.octreeEntries[tiles.w + tile.x + tiles.x * (tile.y + tiles.y * tile.z)];
#else
    const int leafShift = 0;
    int3 clipOrigin = gField.octreeClipOrigins[grid.level].xyz;
    int3 cell = clipOrigin + grid.cell;
    // Front-cache the shared tree at world-aligned 4^3 tiles. Uniform entries
    // remember their larger ancestor extent; mixed entries need at most two descents.
    int3 tile = (cell >> 2) - (clipOrigin >> 2);
    int dim = (gField.clipResolution - 1) / 4 + 1;
    uint entry = gField.octreeEntries[tile.x + dim * (tile.y + dim * (tile.z + dim * grid.level))];
#endif
    int shift = int(entry & 31u);
    uint node = entry >> 5;
    if (node >= 3u)
    {
        int3 octant = (cell >> (leafShift + 1)) & 1;
        node = gField.octreeNodes[node - 3u + uint(octant.x + 2 * octant.y + 4 * octant.z)];
        shift = leafShift + 1;
        if (node >= 3u)
        {
            octant = (cell >> leafShift) & 1;
            node = gField.octreeNodes[node - 3u + uint(octant.x + 2 * octant.y + 4 * octant.z)];
            shift = leafShift;
#if GPIS_TABULATED
            if (node >= 3u)
            {
                uint child = uint((cell.x >> 1) & 1) | uint(cell.y & 2) | uint((cell.z & 2) << 1);
                uint pair = gField.octreeNodes[node - 3u + (child >> 1)];
                uint mask = (pair >> ((child & 1u) * 16u)) & 0xffffu;
                bool uniformChild = mask == 0u || mask == 0x5555u || mask == 0xaaaau;
                uint sub = uint((cell.x & 1) + 2 * (cell.y & 1) + 4 * (cell.z & 1));
                node = (mask >> (2u * sub)) & 3u;
                shift = uniformChild ? 1 : 0;
            }
#endif
        }
    }
    // A deeper split can intersect a coarse cell near a fine window. Keep the
    // entire coarse interpolation piece when the tree cannot classify it.
    int size = 1 << shift;
    // The last cell along each axis has exactly the node's outward face.
    // Reuse the DDA arithmetic and its canonical LOD boundary handling.
    grid.cell = (cell & -size) - clipOrigin + max(grid.step, 0) * (size - 1);
#if GPIS_TABULATED
    grid.cell = min(grid.cell, clipCellCount(grid.level) - 1);
#endif
    float3 faces = grid.nextFaces();
    regionEnd = min(grid.end, min(faces.x, min(faces.y, faces.z)));
    return node == 1u ? 1.f : (node == 2u ? -1.f : 0.f);
}

// Seek inside the same clip level without changing the ray frame used to
// evaluate its Hermite pieces. At a face the downstream cell owns the ray.
int3 unifiedCellAfterJump(ClipRayGrid grid, float t)
{
    int3 lastCell = clipCellCount(grid.level) - 1;
    float3 p = grid.p + (t - grid.begin) * grid.indexDir;
    int3 face = int3(round(p));
    grid.cell = face - max(grid.step, 0);
    float3 crossing = grid.nextFaces();
    // The nearest lattice plane separates the two possible cells. Resolve
    // its half-open ownership with the same time test as an ordinary DDA step.
    int3 cell;
    [unroll] for (int k = 0; k < 3; ++k)
    {
        if (grid.step[k] == 0) cell[k] = int(floor(p[k]));
        else
        {
            bool lower = grid.step[k] > 0 ? t < crossing[k] : t >= crossing[k];
            cell[k] = face[k] - int(lower);
        }
    }
    return clamp(cell, int3(0), lastCell);
}

#ifdef GPIS_ADAPTIVE_NODES
#include "AdaptiveNodes.slang"
#endif

#ifndef GPIS_GRID_ONLY
#ifndef GPIS_TRANSVERSE_MODE
#define GPIS_TRANSVERSE_MODE 0
#endif

#if GPIS_TRANSVERSE_MODE >= 2 && GPIS_TRANSVERSE_MODE != 5
StructuredBuffer<uint> gTransverseLookup;
StructuredBuffer<float4> gTransverseAxes;

// Diagnostic conditional laws evaluated only after a root has been found.
// Trilinear interpolation mixes probabilities, never the unsigned axes.
float3 empiricalTransverseGradient(int3 cell, float3 f, float3 d, float axial, float2 z, uint seed, float3 fallback, float3 drift)
{
    if (abs(axial) < 1.e-6f) return fallback;
    float support = 0.f;
#if GPIS_TRANSVERSE_MODE == 2 || GPIS_TRANSVERSE_MODE == 6
    float3 diagonal = 0.f, off = 0.f;
#else
    float total = 0.f;
    float4 choices[16];
#endif
    [unroll] for (int j = 0; j < 8; ++j)
    {
        int3 offset = int3(j & 1, (j >> 1) & 1, j >> 2);
        float3 w = lerp(1.f - f, f, float3(offset));
        uint id = gTransverseLookup[spatialNodeIndex(cell + offset)];
        [unroll] for (int k = 0; k < 2; ++k)
        {
            float4 component = gTransverseAxes[2u * id + uint(k)];
            float3 a = component.xyz;
            float weight = w.x * w.y * w.z * component.w;
            support += weight;
#if GPIS_TRANSVERSE_MODE == 2 || GPIS_TRANSVERSE_MODE == 6
            diagonal += weight * a * a;
            off += weight * a.xxy * a.yzz;
#else
#if GPIS_TRANSVERSE_MODE == 3 || GPIS_TRANSVERSE_MODE == 7
            weight *= abs(dot(d, a));
#endif
            choices[2 * j + k] = float4(a, weight);
            total += weight;
#endif
        }
    }
    if (support < 1.e-4f) return fallback;
#if GPIS_TRANSVERSE_MODE == 2 || GPIS_TRANSVERSE_MODE == 6
    // Unit-gradient second moment in world units, with an isotropic floor.
    float scale = .95f / support;
    float3 center = GPIS_TRANSVERSE_MODE == 6 ? drift : float3(0.f);
    return latticeConditionedGradient(d, center, axial, 1.f, diagonal * scale + .05f / 3.f, off * scale, z);
#else
    if (total < 1.e-6f) return fallback;
    float u = (float(latticeHash(seed ^ 0xe51b2f6du) >> 9) + .5f) / 8388608.f;
    float threshold = u * total;
    float cumulative = 0.f;
    float3 axis = 0.f;
    [unroll] for (int i = 0; i < 16; ++i)
    {
        if (choices[i].w > 0.f && cumulative <= threshold) axis = choices[i].xyz;
        cumulative += choices[i].w;
    }
#if GPIS_TRANSVERSE_MODE == 7
    // A common shading law for local extinction and GP hits. No axial derivative.
    return dot(d, axis) > 0.f ? -axis : axis;
#else
    // Keep the cubic derivative exactly, capping only the transverse ratio.
    float dotAxis = dot(d, axis);
    float ratio = axial * sign(dotAxis) / max(abs(dotAxis), .05f);
    float3 gradient = axial * d + ratio * (axis - dotAxis * d);
    return gradient + (axial - dot(gradient, d)) * d;
#endif
#endif
}
#endif

#if GPIS_TRANSVERSE_MODE == 7
float3 canopyShadingNormal(float3 pos, float3 d, uint seed, float3 raw)
{
    int3 cell = clamp(int3(floor(pos)), int3(0), gField.mountainCells - 1);
    // Resolved wood and its boundary retain the original geometry and normals.
    // Wood sigma is .035 h; the trained canopy's lower bound exceeds .06 h.
    [unroll] for (int j = 0; j < 8; ++j)
    {
        float sigma = clipNode(0, cell + int3(j & 1, (j >> 1) & 1, j >> 2)).y;
        if (sigma > 0.f && sigma < .05f * gField.clipLevels[0].w) return raw;
    }
    return empiricalTransverseGradient(cell, saturate(pos - float3(cell)), d, -1.f, 0.f, seed, -d, 0.f);
}
#endif

#ifdef GPIS_LOCAL_CHANNELS
#include "Macrofacet.slang"
StructuredBuffer<uint> gLocalLookup;
StructuredBuffer<float> gLocalRates;

// Invert one exponential optical-depth draw along the entire DDA flight.
// Return false only when the original wood GP must handle this cell.
bool localCanopyCell(ClipRayGrid grid, float3 d, float start, float stop, inout float remaining, out float eventT)
{
    eventT = -1.f;
    uint ids[8];
    uint largest = 0u;
    [unroll] for (int i = 0; i < 8; ++i)
    {
        int3 node = grid.cell + int3(i & 1, (i >> 1) & 1, i >> 2);
        ids[i] = gLocalLookup[spatialNodeIndex(node)];
        largest = max(largest, ids[i]);
    }
    if (largest == 0xffffffffu) return false;
    if (largest == 0u || !(stop > start)) return true;
    UnifiedFieldCell localField;
    [unroll] for (int i = 0; i < 8; ++i)
    {
        uint idx = ids[i] * GPIS_LOCAL_CHANNELS;
        float projected = 0.f;
#if GPIS_LOCAL_CHANNELS == 7
        float3 diag = float3(gLocalRates[idx+1], gLocalRates[idx+2], gLocalRates[idx+3]);
        float3 off = float3(gLocalRates[idx+4], gLocalRates[idx+5], gLocalRates[idx+6]);
        projected = dot(diag, d*d) + 2.f * dot(off, d.xxy*d.yzz);
#endif
        localField.nodes[i] = float4(gLocalRates[idx], projected, 1.f, 0.f);
    }
    float lengthH = (stop - start) / grid.voxelWidth;
    int steps = max(1, int(ceil(4.f * lengthH)));
    float width = lengthH / float(steps);
    float3 base = grid.p - float3(grid.cell) + (start - grid.begin) * grid.indexDir;
    [loop] for (int j = 0; j < steps; ++j)
    {
        UnifiedFieldSample p = localField.evaluate(saturate(base + ((float(j) + .5f) * width) * d));
        float rate = p.value.x;
#if GPIS_LOCAL_CHANNELS == 7
        float u = p.value.x;
        float g = -p.rayDerivative(d).x;
        float s = sqrt(max(p.value.y, 1.e-8f));
        float v = g / s;
        float projectedArea = v < -2.5f ? statTailMoments(v).x : v * statCdf(v) + statPdf(v);
        rate = u < 5.99f ? statPdf(u) / max(statCdf(u), 1.e-20f) * s * max(0.f, projectedArea) : 0.f;
#endif
        if (rate > 0.f && remaining <= width * rate)
        {
            eventT = min(stop, start + (float(j) * width + remaining / rate) * grid.voxelWidth);
            break;
        }
        remaining -= width * rate;
    }
    return true;
}
#endif

// Values shared by every flight of one path, including shadow rays. A fresh
// flight seed changes the 1D realization but does not pick a new mixture GP.
struct UnifiedPath
{
    uint groupIndex;
    bool secondComponent;
    bool anyHit;
};

bool intersectUnifiedGrid(float3 origin, float3 direction, float tNear, float tFar, uint seed,
                          float spacing, float radiusInEll, float fieldBandSigma, bool conditioned, float3 birthGradient,
                          UnifiedPath path, out float hitDistance, out float3 hitGradient, out float cloudWeight
#if GPIS_BAKED_MATERIAL
                          , out SdfMaterialHit materialHit
#endif
                          , int objectIndex)
{
#if GPIS_BAKED_MATERIAL
    materialHit = {};
#endif
    hitDistance = cloudWeight = 0.f;
    hitGradient = 0.f;
    float limit = tFar - tNear;
    if (!(limit > 0.f)) return false;
    origin += tNear * direction;
    conditioned = conditioned && tNear == 0.f;
#if GPIS_LATTICE_MODE
    TwoLevelFlight flight = {};
    flight.level = -1000;
    flight.seed = seed;
    float anchor = CB.gLatticeBaseEll[objectIndex];
    flight.baseEll = anchor > 0.f ? anchor : gField.objectParams[objectIndex].x;
    int3 axes = gField.ellMask[objectIndex].xyz;
    bool linearEll = axes.x + axes.y + axes.z >= -1;
#else
    UnifiedFlight initial = {};
    initial.groupIndex = path.groupIndex;
    initial.cachedPairs = int2(0, -1);
    initial.seed = seed;
    initial.spacing = spacing;
    initial.radiusInEll = radiusInEll;
#if GPIS_SIGNED_PHASE
    initial.sharedZ = latticeGaussianPair(0, latticeHash(seed ^ 0x139bfc81u)).x;
#endif
#ifdef GPIS_RANDOM_LATTICE_PHASE
    // Separate hash stream from the Gaussian pairs. Keep the phase across
    // octree jumps and level changes, including the partial piece at birth.
    initial.phase = (float(latticeHash(seed ^ 0xb5297a4du) >> 9) + 0.5f) / 8388608.f;
#endif
#if GPIS_MULTISCALE_ACF
    MultiscaleFlight flight = {};
    flight.fast = initial;
    flight.slow = initial;
#ifdef GPIS_JOINT
    float2 sourceSpacing = jointSourceSpacing(direction);
    flight.fast.spacing = sourceSpacing.x;
    flight.slow.spacing = sourceSpacing.y;
#endif
#if GPIS_CLOUD_PAIR_SPACING > 0
    flight.slow.spacing = CB.gLatticeSpacingInEll * gField.octreeMaxLength;
#endif
    flight.slow.groupIndex += kUnifiedGroupSize;
    // Separate coefficient keys even across octree jumps and cell boundaries.
    flight.slow.seed ^= 0x50000000u;
#else
    UnifiedFlight flight = initial;
#endif
#endif
    ClipRayGrid grid = beginClipRayGrid(origin, direction, 0.f, limit, objectIndex);
    bool positiveOnLeft = !conditioned;
    float orientation = 1.f;
    float t = 0.f;
    bool useOctree = (GPIS_TABULATED != 0 || !GPIS_NATIVE_GRID) && fieldBandSigma > 0.f && gField.octreeNodeCount != 0u;
    float unknownEnd = 0.f;
    float birthEnd = conditioned ? 0.f : -1.f;
#ifdef GPIS_LOCAL_CHANNELS
    float remaining = -log((float(latticeHash(seed ^ 0x862fb5d9u) >> 9) + .5f) / 8388608.f);
    useOctree = false; // A GP sign bound does not bound the local extinction.
#endif
#if !GPIS_LATTICE_MODE && !defined(GPIS_KNOT_SUBDIVISIONS)
    float cachedT = -1.f;
    float2 cachedParameters = 0.f;
    float4 cachedKernel = 0.f;
#ifdef GPIS_JOINT
    float2 cachedAngle = 0.f;
    float4 cachedLong = 0.f;
    float cachedFaceValue = 0.f;
#endif
#if GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
    float2 cachedSplit = 0.f;
#endif
#endif
    [loop] while (t < limit)
    {
        // Initialize Renewal+ in the first cell. Beyond it, reuse the ordinary
        // prior sign cuts even within the correction's support. These cuts
        // are statistical and do not bound the conditioned field.
        if (useOctree && t >= unknownEnd && (!conditioned || t > 0.f)
#ifdef GPIS_JOINT_CLIP
            && !(tNear > 0.f && t == 0.f)
#endif
            )
        {
            // Gather a run of empty nodes before lanes enter the expensive
            // per-knot code. A candidate leaf is queried once until its exit.
            [loop] for (;;)
            {
                float nodeEnd;
                float side = unifiedOctreeRegion(grid, nodeEnd);
                if (side == 0.f || !(nodeEnd > t))
                {
                    unknownEnd = nodeEnd;
                    break;
                }
                if (t == 0.f) orientation = side;
                positiveOnLeft = orientation * side > 0.f;
                t = nodeEnd;
                if (t >= limit) return false;
                if (t >= grid.end) grid = beginClipRayGrid(origin, direction, t, limit, objectIndex);
                else grid.cell = unifiedCellAfterJump(grid, t);
            }
        }
        float3 edges = grid.nextFaces();
        float nearest = min(edges.x, min(edges.y, edges.z));
        float cellEnd = min(nearest, grid.end);
#ifdef GPIS_LOCAL_CHANNELS
        float eventT;
        if (localCanopyCell(grid, direction, t, cellEnd, remaining, eventT))
        {
            if (eventT >= 0.f)
            {
                hitDistance = tNear + eventT;
                hitGradient = -direction;
                materialHit.indexPoint = grid.p + (eventT - grid.begin) * grid.indexDir;
                // Use the same mean-surface projection for sparse material holes.
                UnifiedFieldCell original = loadUnifiedCell(grid, path.secondComponent);
                UnifiedFieldSample p = original.evaluate(saturate(materialHit.indexPoint - float3(grid.cell)));
                materialHit.mean = p.value.x;
                materialHit.meanGradient = float3(p.dx.x, p.dy.x, p.dz.x) / grid.voxelWidth;
                return true;
            }
            t = max(t, cellEnd);
            if (t >= limit) break;
            [unroll] for (int k = 0; k < 3; ++k)
                if (edges[k] <= t) grid.cell[k] += grid.step[k];
            positiveOnLeft = true;
            orientation = 1.f;
            continue;
        }
#endif
#ifdef GPIS_TRAVERSAL_STATS
        traversalWork.x++;
#endif
        UnifiedFieldCell cell = loadUnifiedCell(grid, path.secondComponent);
#ifdef GPIS_JOINT
        // The sparse sign mask is conservative only at the baked band.
        // The octree already tested that band, including both shell sides.
        float side = 0.f;
#elif GPIS_FIXED_CLOUD_GRID
        // Compare the single and two-scale grids using the same prior band.
        // Rotation of the two unit priors preserves the total amplitude.
        // Initialize Renewal+ before taking any statistical shortcut.
        float side = 0.f;
        if (fieldBandSigma > 0.f && (!conditioned || t > 0.f))
        {
            float4 lo, hi;
            cell.channelRange(lo, hi);
            float band = fieldBandSigma * hi.y;
            side = lo.x > band ? 1.f : (hi.x < -band ? -1.f : 0.f);
        }
#elif GPIS_LATTICE_MODE
        // The varying-kernel bound does not apply to a mixture. Outside the
        // octree only skip provably deterministic, same-sign cells.
        float4 lo, hi;
        cell.channelRange(lo, hi);
        float side = hi.y > 0.f || (t == 0.f && conditioned) ? 0.f : (lo.x > 0.f ? 1.f : (hi.x < 0.f ? -1.f : 0.f));
#else
        float side = (t == 0.f && conditioned) ? 0.f : flight.cellSign(cell, t, cellEnd);
#endif
        if (side != 0.f)
        {
            if (t == 0.f) orientation = side;
            positiveOnLeft = orientation * side > 0.f;
            t = max(t, cellEnd);
        }
        else
        {
            float3 base = grid.p - float3(grid.cell);
            float3 f = saturate(base + (t - grid.begin) * grid.indexDir);
            UnifiedFieldSample p = cell.evaluate(f);
            float2 left;
#ifdef GPIS_JOINT
            float2 longLeft;
#endif
#ifdef GPIS_ADAPTIVE_STEPS
            float2 leftUnit = 0.f;
            AdaptivePending pending = {};
            int predictor = -1;
            if (cellEnd - max(t, birthEnd) > 2.f * spacing)
                predictor = adaptiveKernel(cell, objectIndex);
#endif
#if !GPIS_LATTICE_MODE
            if (t == 0.f && conditioned)
            {
                // Renewal+ passes the last raw gradient. Only its projection enters this 1D flight.
                float outgoingSlope = dot(birthGradient, direction);
                float2 target = float2(-p.value.x, outgoingSlope - p.rayDerivative(grid.indexDir).x);
#if GPIS_MULTISCALE_ACF
                birthEnd = flight.condition(p, grid.indexDir, target);
#ifdef GPIS_JOINT
                LatticeProfile a, b;
                jointProfiles(p, grid.indexDir, false, a, b);
                VaryingLatticeSample y = flight.slow.sampleProfile(t, b);
                longLeft = float2(y.value, y.slope);
#endif
#elif GPIS_SIGNED_PHASE
                flight.conditionSigned(p, grid.indexDir, target);
                // The shared correction has no finite support. Keep it active
                // for detailed tests along the entire flight.
                birthEnd = limit;
#else
                flight.birth = varyBirth(p.rayProfile(grid.indexDir), spacing, radiusInEll, 1.f, seed, target, flight.phase);
                if (flight.birth.active)
                {
#if GPIS_TABULATED
                    float maxEll = gField.objectParams[objectIndex].z;
#else
                    float maxEll = gField.octreeMaxLength;
#endif
                    birthEnd = radiusInEll * (flight.birth.profile.ell + maxEll) + spacing;
                }
#endif
                left = float2(0.f, outgoingSlope);
                orientation = outgoingSlope < 0.f ? -1.f : 1.f;
            }
#ifndef GPIS_KNOT_SUBDIVISIONS
            else
            {
                bool reuse = t == cachedT && all(p.value.yz == cachedParameters);
#ifdef GPIS_JOINT
                reuse = reuse && p.angle.x == cachedAngle.x;
#endif
#if GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
                reuse = reuse && p.value.w == cachedSplit.x;
#endif
                if (reuse)
                {
                    // The kernel matches at this face, but trilinear derivatives are one-sided.
                    float4 d = p.rayDerivative(grid.indexDir);
                    left = float2(p.value.x + cachedKernel.x, d.x + (cachedKernel.y + dot(cachedKernel.zw, d.yz)));
#ifdef GPIS_ADAPTIVE_STEPS
                    leftUnit = adaptiveUnitJet(p.value.y, cachedKernel.z, cachedKernel.y, spacing);
#endif
#if GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
                    left.y += cachedSplit.y * d.w;
#ifdef GPIS_JOINT
                    left.y += cachedAngle.y * dot(p.angle.yzw, grid.indexDir);
                    LatticeProfile a, b;
                    jointProfiles(p, grid.indexDir, false, a, b);
                    longLeft = float2(cachedLong.x, cachedLong.y + dot(cachedLong.zw, b.gradientY));
#endif
#endif
                }
                else
                {
#if GPIS_CLOUD_PAIR_SPACING == 2
                    flight.prepareLong(t);
#endif
                    VaryingLatticeSample startNoise = flight.noiseAt(t, p, grid.indexDir);
#ifdef GPIS_JOINT
                    longLeft = startNoise.longJet;
#endif
                    left = float2(p.value.x + startNoise.value, p.rayDerivative(grid.indexDir).x + startNoise.slope);
#ifdef GPIS_ADAPTIVE_STEPS
                    leftUnit = adaptiveUnitJet(p.value.y, startNoise.parameterResponse.x, startNoise.fixedSlope, spacing);
#endif
                }
#ifdef GPIS_JOINT
                // Adjacent cells own different derivatives, but share one
                // endpoint value. Reconstructing the same face in two local
                // coordinate systems can round a near-zero value across zero.
                // Carry the previous cubic's exact endpoint even if parameter
                // roundoff required recomputing the one-sided slopes.
                if (t == cachedT)
                {
                    left.x = cachedFaceValue;
                    longLeft.x = cachedLong.x;
                }
#endif
#ifdef GPIS_JOINT_CLIP
                // F<0 on entry means that the clip plane itself is solid.
                // Reuse the first sample so surviving rays remain void-conditioned.
                if (tNear > 0.f && t == 0.f && left.x < 0.f)
                {
                    hitDistance = tNear;
                    hitGradient = jointEntryNormal(grid.p, direction);
                    materialHit.indexPoint = grid.p;
                    materialHit.objectIndex = objectIndex;
                    materialHit.localEll = p.value.z;
                    return true;
                }
#endif
                if (t == 0.f) orientation = left.x < 0.f ? -1.f : 1.f;
            }
#ifdef GPIS_ADAPTIVE_NODES
            if (useOctree && cellEnd < grid.end && left.x != 0.f)
            {
                float jump;
                int3 nextCell;
                float margin = gNodeSigma + (t <= birthEnd ? flight.birth.correctionNorm : 0.f);
                if (adaptiveNodeJump(grid, t, cellEnd, p.value.x, left.x, margin, spacing, jump, nextCell))
                {
#ifdef GPIS_NODE_STATS
                    nodeWork.y++;
                    int3 planes = abs(nextCell - grid.cell);
                    nodeWork.z += uint(planes.x + planes.y + planes.z);
                    nodeWork.w += uint(t <= birthEnd);
#endif
                    if (jump >= limit) return false;
                    positiveOnLeft = orientation * left.x > 0.f;
                    grid.cell = nextCell;
                    t = jump;
                    continue;
                }
            }
#endif
            int nextKnot = flight.firstKnotAfter(t);
#endif
#ifdef GPIS_REFINE_DENSITY_ROOTS
            float subEnd = cellEnd;
#endif
#endif
            [loop] while (t < cellEnd)
            {
#if GPIS_LATTICE_MODE
                LatticeProfile a = p.rayProfile(grid.indexDir);
#ifdef GPIS_WEAVE
                TwoLevelBlend blend = weaveBlend(direction);
#else
                float ellSide = a.gradientY.y;
                if (!linearEll && ellSide == 0.f && lo.z != hi.z)
                {
                    // At a stationary point on a level boundary, choose the
                    // outgoing interval using the first nonzero Taylor term.
                    float3 exitF = saturate(base + (cellEnd - grid.begin) * grid.indexDir);
                    UnifiedFieldSample exitPoint = cell.evaluate(exitF);
                    float delta = exitPoint.value.z - a.ell;
                    float quadratic = 3.f * delta - (cellEnd - t) * exitPoint.rayDerivative(grid.indexDir).z;
                    ellSide = quadratic != 0.f ? quadratic : delta;
                }
                TwoLevelBlend blend = twoLevelBlend(a.ell, flight.baseEll, ellSide);
#endif
                float4 d = p.rayDerivative(grid.indexDir);
                if (t == 0.f && conditioned)
                {
                    float slope = dot(birthGradient, direction);
                    birthEnd = flight.condition(blend, a, float2(-p.value.x, slope - d.x));
                    left = float2(0.f, slope);
                    orientation = slope < 0.f ? -1.f : 1.f;
                }
                float end = min(cellEnd, flight.prepare(t, blend));
                if (!(end > t)) return false;
                if (t != 0.f || !conditioned)
                {
                    VaryingLatticeSample n = flight.noiseAt(t, a, blend);
                    left = float2(p.value.x + n.value, d.x + n.slope);
                    if (t == 0.f) orientation = left.x < 0.f ? -1.f : 1.f;
                }
                float3 g = saturate(base + (end - grid.begin) * grid.indexDir);
                UnifiedFieldSample q = cell.evaluate(g);
#ifdef GPIS_WEAVE
                TwoLevelBlend rb = blend;
#else
                float2 cut = float2(1.f, q.value.z);
                if (lo.z < blend.ell.x || hi.z > blend.ell.y)
                    cut = twoLevelScaleCut(a, q.rayProfile(grid.indexDir), end - t, blend.ell, linearEll);
                if (cut.x < 1.f)
                {
                    // Snap ell at the cut so the next piece takes the outgoing
                    // derivative. At sub-ULP cuts advance to the next float.
                    float nextTime = asfloat(max(asuint(t) + 1u, 0x00800000u));
                    end = min(end, max(nextTime, t + cut.x * (end - t)));
                    g = saturate(base + (end - grid.begin) * grid.indexDir);
                    q = cell.evaluate(g);
                    q.value.z = cut.y;
                }
                TwoLevelBlend rb = twoLevelWeights(q.value.z, blend.level, blend.ell);
#endif
                VaryingLatticeSample rightNoise = flight.noiseAt(end, q.rayProfile(grid.indexDir), rb);
#elif defined(GPIS_KNOT_SUBDIVISIONS)
                flight.prepareJets(t, grid);
                float end = min(flight.jetTimes.y, cellEnd);
                if (!(end > t)) return false;
                if (t != 0.f || !conditioned)
                {
                    left = flight.cachedFieldJet(t, p, grid.indexDir);
                    if (t == 0.f) orientation = left.x < 0.f ? -1.f : 1.f;
                }
                float3 g = saturate(base + (end - grid.begin) * grid.indexDir);
                UnifiedFieldSample q = cell.evaluate(g);
                float2 right = flight.cachedFieldJet(end, q, grid.indexDir);
#else
#ifdef GPIS_ADAPTIVE_STEPS
                // Never bridge birth conditioning, partial intervals or voxel
                // faces (their one-sided field derivatives can differ).
                int count = 1;
                if (predictor >= 0 && t > birthEnd)
                    count = pending.choose(flight, nextKnot, t, cellEnd);
                int lastKnot = nextKnot + count - 1;
                float knotEnd = flight.knotTime(lastKnot);
#else
                float knotEnd = flight.knotTime(nextKnot);
#endif
                float end = min(knotEnd, cellEnd);
#if GPIS_CLOUD_PAIR_SPACING == 2
                // Also support nonintegral length ratios. Stop at the next
                // long knot without advancing the short knot counter there.
                flight.prepareLong(t);
                end = min(end, flight.longTimes.y);
#endif
#ifdef GPIS_REFINE_DENSITY_ROOTS
                end = min(end, subEnd);
                subEnd = cellEnd;
                bool initialSide = positiveOnLeft;
#endif
                if (!(end > t)) return false; // Arclength exceeds float knot resolution.
                float3 g = saturate(base + (end - grid.begin) * grid.indexDir);
                UnifiedFieldSample q = cell.evaluate(g);
#ifdef GPIS_ADAPTIVE_STEPS
                VaryingLatticeSample rightNoise = {};
                float4 jet;
                if (!pending.fetch(lastKnot, jet))
                {
                    rightNoise = flight.noiseAt(end, q, grid.indexDir);
                    jet.xy = float2(q.value.x + rightNoise.value, q.rayDerivative(grid.indexDir).x + rightNoise.slope);
                    jet.zw = adaptiveUnitJet(q.value.y, rightNoise.parameterResponse.x, rightNoise.fixedSlope, spacing);
                }
                float2 right = jet.xy;
                if (count > 1)
                {
                    if (!adaptiveEmpty(predictor, count, lastKnot, cell, f, g, grid.indexDir * spacing, spacing,
                                       left, right, float4(leftUnit, jet.zw)))
                    {
                        pending.save(count, lastKnot, jet);
                        continue;
                    }
#ifdef GPIS_TRAVERSAL_STATS
                    if (count == 4) traversalWork.w++;
                    else traversalWork.z++;
#endif
                    positiveOnLeft = orientation * right.x > 0.f;
                    nextKnot += count;
                    t = end;
                    f = g;
                    left = right;
                    leftUnit = jet.zw;
                    continue;
                }
                leftUnit = jet.zw;
#else
                VaryingLatticeSample rightNoise = flight.noiseAt(end, q, grid.indexDir);
#endif
#endif
#if !defined(GPIS_KNOT_SUBDIVISIONS) && !defined(GPIS_ADAPTIVE_STEPS)
                float2 right = float2(q.value.x + rightNoise.value, q.rayDerivative(grid.indexDir).x + rightNoise.slope);
#endif
                float width = end - t;
                // Spatially varying kernel weights are nonlinear. Hermite interpolation
                // matches their value and total ray derivative on both ends of this piece.
                float4 poly = latticeHermite(left * float2(1.f, width), right * float2(1.f, width));
                float u;
                if (latticeFirstDowncrossing(orientation * poly, orientation * right.x, positiveOnLeft, u, path.anyHit))
                {
                    if (path.anyHit) return true;
                    float at = t + u * width;
                    float3 hitLocal = lerp(f, g, u);
                    UnifiedFieldSample h = cell.evaluate(hitLocal);
#if GPIS_LATTICE_MODE
#ifdef GPIS_WEAVE
                    TwoLevelBlend hb = blend;
#else
                    TwoLevelBlend hb = twoLevelWeights(h.value.z, blend.level, blend.ell);
#endif
                    VaryingLatticeSample n = flight.noiseAt(at, h.rayProfile(grid.indexDir), hb);
#else
                    VaryingLatticeSample n = flight.noiseAt(at, h, grid.indexDir);
#endif
#ifdef GPIS_REFINE_DENSITY_ROOTS
                    // A steep vacuum fade can create a spurious crossing of the
                    // Hermite approximant. Check the actual sample on this same
                    // flight. Retry the left half first, retaining the birth jet
                    // and lattice phase. Each new segment is still cubic.
                    float mid = t + .5f * width;
                    if (abs(h.value.x + n.value) > max(.02f * h.value.y, 1.e-5f) &&
                        width > spacing / 256.f && t < mid && mid < end)
                    {
                        positiveOnLeft = initialSide;
                        subEnd = mid;
                        continue;
                    }
#endif
                    // Chain rule for the mean and local kernel parameters in all three
                    // axes; the actual Hermite slope fixes the axial component exactly.
                    float4 response = float4(1.f, n.parameterResponse, 0.f);
#if GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
                    response.w = n.splitResponse;
#endif
                    float3 grad = float3(dot(h.dx, response), dot(h.dy, response), dot(h.dz, response)) / grid.voxelWidth;
                    float axial = latticePolynomialJet(poly, u).y / width;
                    float3 raw;
#if GPIS_GRADIENT_MOMENTS && GPIS_SPATIAL_FIT
                    if (gField.spatialEnabled != 0u)
                    {
                        SpatialPrecision hitQ = spatialHitPrecision(grid.cell, hitLocal, path.secondComponent);
#if GPIS_TRANSVERSE_MODE == 1
                        float2 z = 0.f;
#else
                        float2 z = latticeGaussianPair(0, latticeHash(seed ^ 0x7c8a3579u));
#endif
                        float3 drift = GPIS_TRANSVERSE_MODE == 5 ? float3(0.f) : grad;
                        raw = latticeConditionedGradient(direction, drift, axial, n.variance,
                                                         hitQ.diagonal.xyz, hitQ.offDiagonal.xyz, z);
#if GPIS_TRANSVERSE_MODE >= 2 && GPIS_TRANSVERSE_MODE != 5 && GPIS_TRANSVERSE_MODE != 7
                        raw = empiricalTransverseGradient(grid.cell, hitLocal, direction, axial, z, seed, raw, grad);
#endif
                    }
                    else
#endif
#ifdef GPIS_JOINT
                    // Hermite interpolation is linear in the endpoint jets.
                    // Evaluate only the long component at this root. The short
                    // component is the difference from the same total cubic.
                    float2 scale = float2(1.f, width);
                    float4 longPoly = latticeHermite(longLeft * scale, rightNoise.longJet * scale);
                    float2 longJet = latticePolynomialJet(longPoly, u) / scale;
                    float3 muGrad = float3(h.dx.x, h.dy.x, h.dz.x) / grid.voxelWidth;
                    float3 angleGrad = h.angle.yzw / grid.voxelWidth;
                    grad += n.angleResponse * angleGrad;
                    float sn, cs;
                    sincos(h.angle.x, sn, cs);
                    float3 longDrift = (sn * float3(h.dx.y, h.dy.y, h.dz.y) * n.longResponse.x +
                                        float3(h.dx.w, h.dy.w, h.dz.w) * n.longResponse.y) / grid.voxelWidth +
                                       (max(0.f, cs) * h.value.y * n.longResponse.x) * angleGrad;
                    JointGeometry params = jointInterpolate(grid.cell, hitLocal);
                    float3 longGrad = latticeConditionedGradient(direction, longDrift, longJet.y, n.longVariance,
                        params.longQ.xyz, float3(params.longQ.w, params.crossQ.zw),
                        latticeGaussianPair(0, latticeHash(seed ^ 0xa81f85b5u)));
                    float3 shortGrad = latticeConditionedGradient(direction, grad - muGrad - longDrift,
                        axial - dot(muGrad, direction) - longJet.y, max(0.f, n.variance - n.longVariance),
                        params.shortQ.xyz, float3(params.shortQ.w, params.crossQ.xy),
                        latticeGaussianPair(0, latticeHash(seed ^ 0x7c8a3579u)));
                    raw = muGrad + shortGrad + longGrad;
                    raw += direction * (axial - dot(raw, direction));
                    materialHit.longValue = longJet.x;
                    materialHit.longGradient = longGrad;
#elif defined(GPIS_WEAVE)
                    float3 folds = weavePieceGradient(flight.high, at, hb.ell.y, h.value.y * hb.w.y, direction, twoLevelSeed(seed, 1));
                    raw = grad + folds;
                    if (hb.w.x > 0.f)
                        raw += weavePieceGradient(flight.low, at, hb.ell.x, h.value.y * hb.w.x, direction, twoLevelSeed(seed, 0));
                    // Correct only the accumulated roundoff of the two Hermite pieces.
                    raw += (axial - dot(raw, direction)) * direction;
                    materialHit.foldSlope = folds.x;
#else
                    {
#if GPIS_LATTICE_MODE
                        float sd = flight.transverseSD(at, h.value.y, hb);
#elif GPIS_FIXED_CLOUD_PAIR
                        float sd = sqrt(n.transverseVariance);
#else
                        float sd = sqrt(n.variance) / h.value.z;
#endif
                        raw = latticeRawSurfaceGradient(direction, grad, axial, 0.f, sd, seed);
#ifdef GPIS_MIRROR_NEE
                        materialHit.gradientDrift = grad;
                        materialHit.axialSlope = axial;
                        materialHit.transverseSD = sd;
#endif
                    }
#endif
                    hitGradient = dot(raw, raw) > 0.f ? raw : -direction;
#if GPIS_BAKED_MATERIAL
                    // Reconstruct from the root's ray distance in grid coordinates for the material lookup.
                    materialHit.indexPoint = grid.p + (at - grid.begin) * grid.indexDir;
                    materialHit.mean = h.value.x;
                    materialHit.meanGradient = float3(h.dx.x, h.dy.x, h.dz.x) / grid.voxelWidth;
                    materialHit.residualGradient = raw - materialHit.meanGradient;
#if GPIS_TABULATED
                    materialHit.objectIndex = objectIndex;
                    materialHit.localEll = h.value.z;
#endif
#endif
                    hitDistance = tNear + at;
#if GPIS_FIXED_CLOUD_PAIR
                    cloudWeight = 1.f;
#elif GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
                    cloudWeight = 0.f;
#else
                    cloudWeight = saturate(h.value.w);
#endif
                    return true;
                }
#if GPIS_LATTICE_MODE || defined(GPIS_KNOT_SUBDIVISIONS)
                t = end;
                f = g;
                p = q;
#else
                if (end == cellEnd)
                {
                    cachedT = end;
                    cachedParameters = q.value.yz;
                    cachedKernel = float4(rightNoise.value, rightNoise.fixedSlope, rightNoise.parameterResponse);
#ifdef GPIS_JOINT
                    cachedFaceValue = right.x;
                    cachedAngle = float2(q.angle.x, rightNoise.angleResponse);
                    LatticeProfile a, b;
                    jointProfiles(q, grid.indexDir, false, a, b);
                    cachedLong = float4(rightNoise.longJet.x, rightNoise.longJet.y - dot(rightNoise.longResponse, b.gradientY),
                                        rightNoise.longResponse);
#endif
#if GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
                    cachedSplit = float2(q.value.w, rightNoise.splitResponse);
#endif
                }
                t = end;
                f = g;
                left = right;
#ifdef GPIS_JOINT
                longLeft = rightNoise.longJet;
#endif
                if (end == knotEnd) ++nextKnot;
#endif
            }
        }
        if (t >= limit) break;
        if (t >= grid.end) grid = beginClipRayGrid(origin, direction, t, limit, objectIndex);
        else
        {
            [unroll] for (int k = 0; k < 3; ++k)
                if (edges[k] <= t) grid.cell[k] += grid.step[k];
        }
    }
    return false;
}

bool unifiedGPISIntersect(float3 origin, float3 direction, float tNear, float tFar, uint seed,
                          float spacing, float radiusInEll, float fieldBandSigma, bool conditioned, float3 birthGradient,
                          UnifiedPath path, out float hitDistance, out float3 hitGradient, out float cloudWeight
#if GPIS_BAKED_MATERIAL
                          , out SdfMaterialHit materialHit
#endif
                          )
{
#if GPIS_TABULATED
    // These media have disjoint boxes. Clip and condition in each object's
    // own ray frame, and restrict the next test to the nearest hit so far.
    hitDistance = tFar;
    cloudWeight = 0.f;
    hitGradient = 0.f;
    materialHit = {};
    bool found = false;
    [loop] for (int id = 0; id < int(gField.objectCount); ++id)
    {
        float4 layout = gField.clipLevels[id];
        float3 upper = layout.xyz + layout.w * gField.validCells[id];
        float2 span = float2(tNear, hitDistance);
        if (!clipBox(origin, direction, layout.xyz, upper, span)) continue;
        float distance, unused;
        float3 gradient;
        SdfMaterialHit candidate;
        float localSpacing = spacing * gField.objectParams[id].x;
        if (intersectUnifiedGrid(origin, direction, span.x, span.y, seed ^ (uint(id) * 0x915f77f5u),
                                 localSpacing, radiusInEll, fieldBandSigma, conditioned, birthGradient, path,
                                 distance, gradient, unused, candidate, id))
        {
            if (path.anyHit) return true;
            found = true;
            hitGradient = gradient;
            hitDistance = distance;
            materialHit = candidate;
        }
    }
    return found;
#else
    return intersectUnifiedGrid(origin, direction, tNear, tFar, seed, spacing, radiusInEll, fieldBandSigma,
                                conditioned, birthGradient, path, hitDistance, hitGradient, cloudWeight
#if GPIS_BAKED_MATERIAL
                                , materialHit
#endif
                                , 0);
#endif
}
#endif // !GPIS_GRID_ONLY
