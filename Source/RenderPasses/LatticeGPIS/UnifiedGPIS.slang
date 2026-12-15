// One trilinear parameter field with an optional pair of stationary noise levels.
// Decoded channels are mean, amplitude, correlation length (all world units), and cloud weight.
// A multiscale mesh has no cloud and uses the fourth lane for the fitted split.
struct UnifiedFieldSample
{
    float4 value, dx, dy, dz;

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

    void channelRange(out float4 lo, out float4 hi)
    {
        lo = hi = nodes[0];
        [unroll] for (int j = 1; j < 8; ++j)
        {
            lo = min(lo, nodes[j]);
            hi = max(hi, nodes[j]);
        }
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
        }
#endif
#ifdef GPIS_DENSITY_FIRST
        return decodeDensity(s);
#else
        return s;
#endif
    }
};

UnifiedFieldCell loadUnifiedCell(ClipRayGrid grid)
{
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
        cell.nodes[j] = transition ? clipTransitionNode(grid.level, node, parentOffset) : clipNode(grid.level, node);
#if GPIS_SPATIAL_FIT
        if (gField.spatialEnabled != 0u)
        {
#if GPIS_GRADIENT_MOMENTS
            // d^T Q d is linear in Q, so trilinear interpolation agrees with
            // the full precision tensor used by the conditioned hit gradient.
            SpatialPrecision precision = loadSpatialPrecision(node);
            cell.nodes[j].z = projectSpatialPrecision(precision, grid.indexDir * grid.voxelWidth);
#if GPIS_MULTISCALE_ACF
            cell.nodes[j].w = precision.diagonal.w;
#endif
#else
            cell.nodes[j].z = spatialRayLength(node, grid.indexDir * grid.voxelWidth);
#endif
        }
#endif
    }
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
    uint groupIndex;
    int2 cachedPairs; // Inclusive bounds for this flight's seed, phase and birth condition.

    float knotTime(int knot)
    {
        return (float(knot) + phase) * spacing;
    }

    int firstKnotAfter(float t)
    {
        // A clipped segment can begin between knots. Resolve rounding at a
        // coincident face with exactly the same arithmetic used for its end.
        int knot = int(floor(t / spacing - phase));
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
        }
        float margin = 1.e-5f * max(abs(lo.x), abs(hi.x));
        if (lo.x > bound + margin) return 1.f;
        if (hi.x < -bound - margin) return -1.f;
        return 0.f;
    }

    [mutating] VaryingLatticeSample sampleProfile(float t, LatticeProfile profile)
    {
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

    [mutating] VaryingLatticeSample noiseAt(float t, UnifiedFieldSample p, float3 indexDir)
    {
        return sampleProfile(t, p.rayProfile(indexDir));
    }
};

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
    // point to a uniform ancestor or to two levels of 8- and 4-cell nodes.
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

#ifndef GPIS_GRID_ONLY
bool intersectUnifiedGrid(float3 origin, float3 direction, float tNear, float tFar, uint seed,
                          float spacing, float radiusInEll, float fieldBandSigma, bool conditioned, float3 birthGradient,
                          uint groupIndex, out float hitDistance, out float3 hitGradient, out float cloudWeight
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
    initial.groupIndex = groupIndex;
    initial.cachedPairs = int2(0, -1);
    initial.seed = seed;
    initial.spacing = spacing;
    initial.radiusInEll = radiusInEll;
#ifdef GPIS_RANDOM_LATTICE_PHASE
    // Separate hash stream from the Gaussian pairs. Keep the phase across
    // octree jumps and level changes, including the partial piece at birth.
    initial.phase = (float(latticeHash(seed ^ 0xb5297a4du) >> 9) + 0.5f) / 8388608.f;
#endif
#if GPIS_MULTISCALE_ACF
    MultiscaleFlight flight;
    flight.fast = initial;
    flight.slow = initial;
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
#if !GPIS_LATTICE_MODE
    float cachedT = -1.f;
    float2 cachedParameters = 0.f;
    float4 cachedKernel = 0.f;
#if GPIS_MULTISCALE_ACF
    float2 cachedSplit = 0.f;
#endif
#endif
    [loop] while (t < limit)
    {
        if (useOctree && t >= unknownEnd && t > birthEnd)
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
        UnifiedFieldCell cell = loadUnifiedCell(grid);
        float nearest = min(edges.x, min(edges.y, edges.z));
        float cellEnd = min(nearest, grid.end);
#if GPIS_LATTICE_MODE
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
#if !GPIS_LATTICE_MODE
            if (t == 0.f && conditioned)
            {
                float outgoingSlope = dot(birthGradient, direction);
                float2 target = float2(-p.value.x, outgoingSlope - p.rayDerivative(grid.indexDir).x);
#if GPIS_MULTISCALE_ACF
                birthEnd = flight.condition(p, grid.indexDir, target);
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
            else
            {
                bool reuse = t == cachedT && all(p.value.yz == cachedParameters);
#if GPIS_MULTISCALE_ACF
                reuse = reuse && p.value.w == cachedSplit.x;
#endif
                if (reuse)
                {
                    // The kernel matches at this face, but trilinear derivatives are one-sided.
                    float4 d = p.rayDerivative(grid.indexDir);
                    left = float2(p.value.x + cachedKernel.x, d.x + (cachedKernel.y + dot(cachedKernel.zw, d.yz)));
#if GPIS_MULTISCALE_ACF
                    left.y += cachedSplit.y * d.w;
#endif
                }
                else
                {
                    VaryingLatticeSample startNoise = flight.noiseAt(t, p, grid.indexDir);
                    left = float2(p.value.x + startNoise.value, p.rayDerivative(grid.indexDir).x + startNoise.slope);
                }
                if (t == 0.f) orientation = left.x < 0.f ? -1.f : 1.f;
            }
            int nextKnot = flight.firstKnotAfter(t);
#ifdef GPIS_REFINE_DENSITY_ROOTS
            float subEnd = cellEnd;
#endif
#endif
            [loop] while (t < cellEnd)
            {
#if GPIS_LATTICE_MODE
                LatticeProfile a = p.rayProfile(grid.indexDir);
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
                VaryingLatticeSample rightNoise = flight.noiseAt(end, q.rayProfile(grid.indexDir), rb);
#else
                float knotEnd = flight.knotTime(nextKnot);
                float end = min(knotEnd, cellEnd);
#ifdef GPIS_REFINE_DENSITY_ROOTS
                end = min(end, subEnd);
                subEnd = cellEnd;
                bool initialSide = positiveOnLeft;
#endif
                if (!(end > t)) return false; // Arclength exceeds float knot resolution.
                float3 g = saturate(base + (end - grid.begin) * grid.indexDir);
                UnifiedFieldSample q = cell.evaluate(g);
                VaryingLatticeSample rightNoise = flight.noiseAt(end, q, grid.indexDir);
#endif
                float2 right = float2(q.value.x + rightNoise.value, q.rayDerivative(grid.indexDir).x + rightNoise.slope);
                float width = end - t;
                // Spatially varying kernel weights are nonlinear. Hermite interpolation
                // matches their value and total ray derivative on both ends of this piece.
                float4 poly = latticeHermite(left * float2(1.f, width), right * float2(1.f, width));
                float u;
                if (latticeFirstDowncrossing(orientation * poly, orientation * right.x, positiveOnLeft, u))
                {
                    float at = t + u * width;
                    float3 hitLocal = lerp(f, g, u);
                    UnifiedFieldSample h = cell.evaluate(hitLocal);
#if GPIS_LATTICE_MODE
                    TwoLevelBlend hb = twoLevelWeights(h.value.z, blend.level, blend.ell);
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
#if GPIS_MULTISCALE_ACF
                    response.w = n.splitResponse;
#endif
                    float3 grad = float3(dot(h.dx, response), dot(h.dy, response), dot(h.dz, response)) / grid.voxelWidth;
                    float axial = latticePolynomialJet(poly, u).y / width;
                    float3 raw;
#if GPIS_GRADIENT_MOMENTS && GPIS_SPATIAL_FIT
                    if (gField.spatialEnabled != 0u)
                    {
                        SpatialPrecision hitQ = spatialHitPrecision(grid.cell, hitLocal);
                        float2 z = latticeGaussianPair(0, latticeHash(seed ^ 0x7c8a3579u));
                        raw = latticeConditionedGradient(direction, grad, axial, n.variance,
                                                         hitQ.diagonal.xyz, hitQ.offDiagonal.xyz, z);
                    }
                    else
#endif
#if GPIS_LATTICE_MODE
                        raw = latticeRawSurfaceGradient(direction, grad, axial, 0.f, flight.transverseSD(at, h.value.y, hb), seed);
#else
                        raw = latticeRawSurfaceGradient(direction, grad, axial, 0.f, sqrt(n.variance) / h.value.z, seed);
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
#if GPIS_MULTISCALE_ACF
                    cloudWeight = 0.f;
#else
                    cloudWeight = saturate(h.value.w);
#endif
                    return true;
                }
#if GPIS_LATTICE_MODE
                t = end;
                f = g;
                p = q;
#else
                if (end == cellEnd)
                {
                    cachedT = end;
                    cachedParameters = q.value.yz;
                    cachedKernel = float4(rightNoise.value, rightNoise.fixedSlope, rightNoise.parameterResponse);
#if GPIS_MULTISCALE_ACF
                    cachedSplit = float2(q.value.w, rightNoise.splitResponse);
#endif
                }
                t = end;
                f = g;
                left = right;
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
                          uint groupIndex, out float hitDistance, out float3 hitGradient, out float cloudWeight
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
                                 localSpacing, radiusInEll, fieldBandSigma, conditioned, birthGradient, groupIndex,
                                 distance, gradient, unused, candidate, id))
        {
            found = true;
            hitGradient = gradient;
            hitDistance = distance;
            materialHit = candidate;
        }
    }
    return found;
#else
    return intersectUnifiedGrid(origin, direction, tNear, tFar, seed, spacing, radiusInEll, fieldBandSigma,
                                conditioned, birthGradient, groupIndex, hitDistance, hitGradient, cloudWeight
#if GPIS_BAKED_MATERIAL
                                , materialHit
#endif
                                , 0);
#endif
}
#endif // !GPIS_GRID_ONLY
