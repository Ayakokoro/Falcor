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

    // The extrema of the trilinear fields mean +/- k*sigma lie at corners.
    // Their sign bounds the nominal band. Gaussian realizations can exceed it.
    float bandSide(float k)
    {
        float lower = 3.402823466e38f, upper = -3.402823466e38f;
        [unroll] for (int j = 0; j < 8; ++j)
        {
            float mu = nodes[j].x;
            float width = k * nodes[j].y + 1.e-5f * abs(mu);
            lower = min(lower, mu - width);
            upper = max(upper, mu + width);
        }
        return lower > 0.f ? 1.f : (upper < 0.f ? -1.f : 0.f);
    }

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
    bool transition = grid.level < gField.clipCount - 1 &&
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
    }
    return cell;
}

struct UnifiedFlight
{
    uint seed;
    float spacing, radiusInEll;
    VaryingBirth birth;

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

    float cellSign(UnifiedFieldCell cell, float fieldBandSigma, float t, float cellEnd)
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
            if (fieldBandSigma > 0.f)
            {
                float side = cell.bandSide(fieldBandSigma);
                if (side != 0.f) return side;
            }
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

    VaryingLatticeSample noiseAt(float t, UnifiedFieldSample p, float3 indexDir)
    {
        return varyingSample(t, spacing, radiusInEll, 1.f, p.rayProfile(indexDir), seed, birth);
    }

    float2 jet(float t, UnifiedFieldSample p, float3 indexDir)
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

bool unifiedGPISIntersect(float3 origin, float3 direction, float tNear, float tFar, uint seed,
                          float spacing, float radiusInEll, float fieldBandSigma, bool conditioned, float3 birthGradient,
                          out float hitDistance, out float3 hitGradient, out float cloudWeight)
{
    hitDistance = cloudWeight = 0.f;
    hitGradient = 0.f;
    float limit = tFar - tNear;
    if (!(limit > 0.f)) return false;
    origin += tNear * direction;
    conditioned = conditioned && tNear == 0.f;
    UnifiedFlight flight = {};
    flight.seed = seed;
    flight.spacing = spacing;
    flight.radiusInEll = radiusInEll;
    ClipRayGrid grid = beginClipRayGrid(origin, direction, 0.f, limit);
    float3 edges = grid.nextFaces();
    bool positiveOnLeft = !conditioned;
    float orientation = 1.f;
    float t = 0.f;
    [loop] while (t < limit)
    {
        UnifiedFieldCell cell = loadUnifiedCell(grid);
        float nearest = min(edges.x, min(edges.y, edges.z));
        float cellEnd = min(nearest, grid.end);
        float side = (t == 0.f && conditioned) ? 0.f : flight.cellSign(cell, fieldBandSigma, t, cellEnd);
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
                left = float2(0.f, outgoingSlope);
                orientation = outgoingSlope < 0.f ? -1.f : 1.f;
            }
            else
            {
                left = flight.jet(t, p, grid.indexDir);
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
                float2 right = flight.jet(end, q, grid.indexDir);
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
                    hitGradient = latticeSurfaceGradient(direction, grad, axial, 0.f, sqrt(n.variance) / h.value.z, seed);
                    hitDistance = tNear + at;
                    cloudWeight = saturate(h.value.w);
                    return true;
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
        edges = grid.nextFaces();
    }
    return false;
}
