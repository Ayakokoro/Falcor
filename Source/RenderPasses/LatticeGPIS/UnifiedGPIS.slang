// One trilinear parameter field and one Gaussian coefficient sequence per flight.
// Atlas channels are mean, amplitude, correlation length (all world units), and cloud weight.
struct UnifiedFieldSample
{
    float4 value, dx, dy, dz;

    float4 rayDerivative(float3 indexDir)
    {
        return dx * indexDir.x + dy * indexDir.y + dz * indexDir.z;
    }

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
};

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
        return s;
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
        // Project each corner before interpolation. Along this flight the three
        // parameter fields stay trilinear and each ray segment stays cubic.
        if (gField.spatialEnabled != 0u)
            cell.nodes[j].z = spatialRayLength(node, grid.indexDir * grid.voxelWidth);
#endif
    }
    return cell;
}

// Each thread owns a column in these rings. No other thread reads or writes its slots.
static const int kUnifiedPairCapacity = 16; // Power of two for signed pair index wrapping.
static const uint kUnifiedGroupSize = kGPISGroupWidth * kGPISGroupWidth;
groupshared float gUnifiedPairX[kUnifiedPairCapacity * kUnifiedGroupSize];
groupshared float gUnifiedPairY[kUnifiedPairCapacity * kUnifiedGroupSize];

struct UnifiedFlight
{
    uint seed;
    float spacing, radiusInEll;
    VaryingBirth birth;
    uint groupIndex;
    int2 cachedPairs; // Inclusive bounds for this flight's seed and birth condition.

    uint pairSlot(int pair)
    {
        return (uint(pair) & uint(kUnifiedPairCapacity - 1)) * kUnifiedGroupSize + groupIndex;
    }

    void cachePair(int pair)
    {
        float2 z = varyingCoefficientPair(pair, spacing, radiusInEll, 1.f, seed, birth);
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
        if (lo.x <= 0.f && hi.x >= 0.f) return 0.f;
        float bound = 0.f;
        if (hi.y > 0.f)
        {
            // Coefficients corrected at birth are confined to its finite
            // support. Both endpoints of every later piece must miss it.
            if (birth.active && t <= radiusInEll * (birth.profile.ell + hi.z) + spacing) return 0.f;
            if (any(lo.yz != hi.yz)) return 0.f;
            // Successive float(knot)*spacing endpoints can be farther than
            // spacing by a pair of rounding errors on a long flight.
            float knotWidthBound = spacing + 2.4e-7f * cellEnd;
            bound = constantParameterNoiseBound(hi.y, hi.z, min(knotWidthBound, max(0.f, cellEnd - t)));
        }
        float margin = 1.e-5f * max(abs(lo.x), abs(hi.x));
        if (lo.x > bound + margin) return 1.f;
        if (hi.x < -bound - margin) return -1.f;
        return 0.f;
    }

    [mutating] VaryingLatticeSample noiseAt(float t, UnifiedFieldSample p, float3 indexDir)
    {
        LatticeProfile profile = p.rayProfile(indexDir);
        float grid = t / spacing;
        int2 range = varyingPairRange(grid, radiusInEll * profile.ell / spacing);
        if (range.y - range.x >= kUnifiedPairCapacity)
        {
            cachedPairs = int2(0, -1);
            return varyingSample(t, spacing, radiusInEll, 1.f, profile, seed, birth);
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

    [mutating] float2 jet(float t, UnifiedFieldSample p, float3 indexDir)
    {
        VaryingLatticeSample n = noiseAt(t, p, indexDir);
        return float2(p.value.x + n.value, p.rayDerivative(indexDir).x + n.slope);
    }
};

int unifiedNextKnot(float t, float spacing)
{
    int knot = int(floor(t / spacing));
    if (float(knot) * spacing > t) --knot;
    else if (float(knot + 1) * spacing <= t) ++knot;
    return knot + 1;
}

// Find the leaf containing the current DDA cell, in integer units of the
// active level. Its exit is capped at the next LOD boundary.
float unifiedOctreeRegion(ClipRayGrid grid, out float regionEnd)
{
    int3 clipOrigin = gField.octreeClipOrigins[grid.level].xyz;
    int3 cell = clipOrigin + grid.cell;
    // Front-cache the shared tree at world-aligned 4^3 tiles. Uniform entries
    // remember their larger ancestor extent; mixed entries need at most two descents.
    int3 tile = (cell >> 2) - (clipOrigin >> 2);
    int dim = (gField.clipResolution - 1) / 4 + 1;
    uint entry = gField.octreeEntries[tile.x + dim * (tile.y + dim * (tile.z + dim * grid.level))];
    int shift = int(entry & 31u);
    uint node = entry >> 5;
    if (node >= 3u)
    {
        // The tile cache follows every branch down to side four.
        int3 octant = (cell >> 1) & 1;
        node = gField.octreeNodes[node - 3u + uint(octant.x + 2 * octant.y + 4 * octant.z)];
        shift = 1;
        if (node >= 3u)
        {
            octant = cell & 1;
            node = gField.octreeNodes[node - 3u + uint(octant.x + 2 * octant.y + 4 * octant.z)];
            shift = 0;
        }
    }
    // A deeper split can intersect a coarse cell near a fine window. Keep the
    // entire coarse interpolation piece when the tree cannot classify it.
    int size = 1 << shift;
    // The last cell along each axis has exactly the node's outward face.
    // Reuse the DDA arithmetic and its canonical LOD boundary handling.
    grid.cell = (cell & -size) - clipOrigin + max(grid.step, 0) * (size - 1);
    float3 faces = grid.nextFaces();
    regionEnd = min(grid.end, min(faces.x, min(faces.y, faces.z)));
    return node == 1u ? 1.f : (node == 2u ? -1.f : 0.f);
}

// Seek inside the same clip level without changing the ray frame used to
// evaluate its Hermite pieces. At a face the downstream cell owns the ray.
int3 unifiedCellAfterJump(ClipRayGrid grid, float t)
{
    int lastCell = gField.clipResolution - 2;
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
    return clamp(cell, int3(0), int3(lastCell));
}

bool unifiedGPISIntersect(float3 origin, float3 direction, float tNear, float tFar, uint seed,
                          float spacing, float radiusInEll, float fieldBandSigma, bool conditioned, float3 birthGradient,
                          uint groupIndex, out float hitDistance, out float3 hitGradient, out float cloudWeight
#if GPIS_BAKED_MATERIAL
                          , out SdfMaterialHit materialHit
#endif
                          )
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
    UnifiedFlight flight = {};
    flight.groupIndex = groupIndex;
    flight.cachedPairs = int2(0, -1);
    flight.seed = seed;
    flight.spacing = spacing;
    flight.radiusInEll = radiusInEll;
    ClipRayGrid grid = beginClipRayGrid(origin, direction, 0.f, limit);
    bool positiveOnLeft = !conditioned;
    float orientation = 1.f;
    float t = 0.f;
    bool useOctree = !GPIS_NATIVE_GRID && fieldBandSigma > 0.f && gField.octreeNodeCount != 0u;
    float unknownEnd = 0.f;
    float birthEnd = conditioned ? 0.f : -1.f;
    float cachedT = -1.f;
    float2 cachedParameters = 0.f;
    float4 cachedKernel = 0.f;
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
                if (t >= grid.end) grid = beginClipRayGrid(origin, direction, t, limit);
                else grid.cell = unifiedCellAfterJump(grid, t);
            }
        }
        float3 edges = grid.nextFaces();
        UnifiedFieldCell cell = loadUnifiedCell(grid);
        float nearest = min(edges.x, min(edges.y, edges.z));
        float cellEnd = min(nearest, grid.end);
        float side = (t == 0.f && conditioned) ? 0.f : flight.cellSign(cell, t, cellEnd);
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
            if (t == 0.f && conditioned)
            {
                float outgoingSlope = dot(birthGradient, direction);
                float2 target = float2(-p.value.x, outgoingSlope - p.rayDerivative(grid.indexDir).x);
                flight.birth = varyBirth(p.rayProfile(grid.indexDir), spacing, radiusInEll, 1.f, seed, target);
                if (flight.birth.active)
                    birthEnd = radiusInEll * (flight.birth.profile.ell + gField.octreeMaxLength) + spacing;
                left = float2(0.f, outgoingSlope);
                orientation = outgoingSlope < 0.f ? -1.f : 1.f;
            }
            else
            {
                if (t == cachedT && all(p.value.yz == cachedParameters))
                {
                    // The kernel matches at this face, but trilinear derivatives are one-sided.
                    float4 d = p.rayDerivative(grid.indexDir);
                    left = float2(p.value.x + cachedKernel.x, d.x + (cachedKernel.y + dot(cachedKernel.zw, d.yz)));
                }
                else left = flight.jet(t, p, grid.indexDir);
                if (t == 0.f) orientation = left.x < 0.f ? -1.f : 1.f;
            }
            int nextKnot = unifiedNextKnot(t, spacing);
            [loop] while (t < cellEnd)
            {
                float knotEnd = float(nextKnot) * spacing;
                float end = min(knotEnd, cellEnd);
                if (!(end > t)) return false; // Arclength exceeds float knot resolution.
                float3 g = saturate(base + (end - grid.begin) * grid.indexDir);
                UnifiedFieldSample q = cell.evaluate(g);
                VaryingLatticeSample rightNoise = flight.noiseAt(end, q, grid.indexDir);
                float2 right = float2(q.value.x + rightNoise.value, q.rayDerivative(grid.indexDir).x + rightNoise.slope);
                float width = end - t;
                // Spatially varying kernel weights are nonlinear. Hermite interpolation
                // matches their value and total ray derivative on both ends of this piece.
                float4 poly = latticeHermite(left * float2(1.f, width), right * float2(1.f, width));
                float u;
                if (latticeFirstDowncrossing(orientation * poly, orientation * right.x, positiveOnLeft, u))
                {
                    float at = t + u * width;
                    UnifiedFieldSample h = cell.evaluate(lerp(f, g, u));
                    VaryingLatticeSample n = flight.noiseAt(at, h, grid.indexDir);
                    // Chain rule for the mean and local kernel parameters in all three
                    // axes; the actual Hermite slope fixes the axial component exactly.
                    float4 response = float4(1.f, n.parameterResponse, 0.f);
                    float3 grad = float3(dot(h.dx, response), dot(h.dy, response), dot(h.dz, response)) / grid.voxelWidth;
                    float axial = latticePolynomialJet(poly, u).y / width;
                    float3 raw = latticeRawSurfaceGradient(direction, grad, axial, 0.f, sqrt(n.variance) / h.value.z, seed);
                    hitGradient = dot(raw, raw) > 0.f ? raw : -direction;
#if GPIS_BAKED_MATERIAL
                    // Reconstruct from the root's ray distance in grid coordinates for the material lookup.
                    materialHit.indexPoint = grid.p + (at - grid.begin) * grid.indexDir;
                    materialHit.mean = h.value.x;
                    materialHit.meanGradient = float3(h.dx.x, h.dy.x, h.dz.x) / grid.voxelWidth;
                    materialHit.residualGradient = raw - materialHit.meanGradient;
#endif
                    hitDistance = tNear + at;
                    cloudWeight = saturate(h.value.w);
                    return true;
                }
                if (end == cellEnd)
                {
                    cachedT = end;
                    cachedParameters = q.value.yz;
                    cachedKernel = float4(rightNoise.value, rightNoise.fixedSlope, rightNoise.parameterResponse);
                }
                t = end;
                f = g;
                left = right;
                if (end == knotEnd) ++nextKnot;
            }
        }
        if (t >= limit) break;
        if (t >= grid.end) grid = beginClipRayGrid(origin, direction, t, limit);
        else
        {
            [unroll] for (int k = 0; k < 3; ++k)
                if (edges[k] <= t) grid.cell[k] += grid.step[k];
        }
    }
    return false;
}
