// Cached, direction-independent rates for each 4^3 brick.
#ifdef GPIS_JOINT
typedef float4 BrickRates;

int jointTier(float2 p, float guard)
{
    float3 d = p.x - kJointCuts * p.y;
    return d.z > guard ? 3 : (d.y > guard ? 2 : (d.x > guard ? 1 : 0));
}

// Select one of four precomputed constants. No optical-depth integral or
// runtime estimate of the extinction. Each of mu - cut*sigma is cubic on
// this cell chord. Its Bernstein controls certify a lower bound on q.
// Split only to tighten this bound. An ambiguous interval always uses
// the larger majorant, even at the subdivision or floating-point limit.
float jointBrickRate(float4 rates, UnifiedFieldCell cell, ClipRayGrid grid, float t, inout float end)
{
    if (rates.x == rates.w) return rates.x;
    float3 base = grid.p - float3(grid.cell);
    float3 f = saturate(base + t * grid.indexDir);
    float3 g = saturate(base + end * grid.indexDir);
    UnifiedFieldSample p = cell.evaluate(f), r = cell.evaluate(g);
    float2 a = p.value.xy, d = r.value.xy;
    float2 b = a + p.rayDerivative(g-f).xy / 3.f;
    float2 c = d - r.rayDerivative(g-f).xy / 3.f;
    float4 lo, hi;
    cell.channelRange(lo, hi);
    float3 distanceInCells = abs(end * grid.indexDir);
    float cells = max(distanceInCells.x, max(distanceInCells.y, distanceInCells.z));
    float guard = (1.e-5f + 1.e-6f * cells) * (max(abs(lo.x),abs(hi.x)) + 8.f * hi.y);
    int start = jointTier(a, guard);
    [loop] for (uint depth = 0; ; ++depth)
    {
        int first = min(start, jointTier(b, guard));
        int last = min(jointTier(c, guard), jointTier(d, guard));
        int tier = min(first, last);
        float mid = t + .5f * (end - t);
        if (tier == start || depth == 12u || !(mid > t && mid < end)) return rates[tier];
        // Use the rounded cut time in de Casteljau as well. Far from
        // the ray origin the midpoint need not be exactly half a chord.
        float u = (mid - t) / (end - t);
        float2 ab = lerp(a,b,u), bc = lerp(b,c,u), cd = lerp(c,d,u);
        b = ab;
        c = lerp(ab,bc,u);
        d = lerp(c,lerp(bc,cd,u),u);
        end = mid;
    }
}
#else
typedef float BrickRates;
#endif
StructuredBuffer<BrickRates> gMajorants;

BrickRates brickRate(int id, int3 cell)
{
    int3 dims = (clipCellCount(id) + 3) >> 2;
    int3 b = cell >> 2;
    uint index = b.x + dims.x * (b.y + dims.y * b.z);
    if (id != 0)
    {
        int3 n = (clipCellCount(0) + 3) >> 2;
        index += n.x * n.y * n.z;
    }
    return gMajorants[index];
}

// Use an exponential clock in integrated majorant units. Carry the unused
// part across brick and object boundaries. In fixed mode shadow rays use
// the same binary acceptance test as continuation and camera rays.
bool traceDelta(float3 origin, float3 direction, float limit, bool shadow, inout uint state,
                out float transmittance, out Collision event)
{
    event = {};
    transmittance = 1.f;
    float target = -log(draw(state));
    float2 a = statSpan(0, origin, direction, limit);
    float2 b = statSpan(1, origin, direction, limit);
    bool useTree = CB.gFieldBandSigma > 0.f && gField.octreeNodeCount != 0u;
    [loop] for (int i = 0; i < int(gField.objectCount); ++i)
    {
        int id = b.x < a.x ? 1-i : i;
        float2 span = id == 0 ? a : b;
        if (span.x >= span.y) continue;
        float lengthInBox = span.y - span.x;
        ClipRayGrid grid = beginClipRayGrid(origin+span.x*direction, direction, 0.f, lengthInBox, id);
#ifdef GPIS_JOINT_CLIP
        // The continuous local hazard presupposes a void start. First
        // account for the probability mass at a cut face of the specimen.
        if (span.x > 0.f)
        {
            JointGeometry face = jointInterpolate(grid.cell, saturate(grid.p - float3(grid.cell)));
            if (draw(state) < statCdf(-face.field.x / face.field.y))
            {
                transmittance = 0.f;
                if (shadow) return true;
                event.distance = span.x;
                event.entryNormal = jointEntryNormal(grid.p, direction);
                event.material.indexPoint = grid.p;
                event.material.objectIndex = id;
                event.material.localEll = face.field.w;
                return true;
            }
        }
#endif
        float t = 0.f, nextQuery = 0.f;
        [loop] while (t < lengthInBox)
        {
            grid.cell = unifiedCellAfterJump(grid,t);
            if (useTree && t >= nextQuery)
            {
                float side = unifiedOctreeRegion(grid, nextQuery);
                if (side > 0.f && nextQuery > t)
                {
                    t = nextQuery;
                    continue;
                }
            }

#ifdef GPIS_JOINT
            float4 bounds = brickRate(id, grid.cell);
            UnifiedFieldCell cell = loadUnifiedCell(grid);
            float3 edges = grid.nextFaces();
#else
            float rate = brickRate(id,grid.cell);
#ifdef MACRO_FIXED_DELTA
            const bool integrate = false;
#else
            bool integrate = rate < 0.f;
#endif
            int3 lower = grid.cell & -4;
            int3 upper = min(lower+3,clipCellCount(id)-1);
            ClipRayGrid last = grid;
            // Integrate one cell at a time only in flagged bricks.
            if (!integrate) last.cell = lower + max(grid.step,0)*(upper-lower);
            float3 edges = last.nextFaces();
#endif
            float end = min(lengthInBox,min(edges.x,min(edges.y,edges.z)));
            // The octree may now split a majorant brick into smaller regions.
            // Do not step over the start of a culled positive subregion.
            if (useTree && nextQuery > t) end = min(end, nextQuery);
#ifdef GPIS_JOINT
            float rate = jointBrickRate(bounds, cell, grid, t, end);
#endif
            float budget = rate * (end-t);
#ifdef MACRO_FIXED_DELTA
            if (!(end > t) || !(rate >= 0.f) || !isfinite(budget))
            {
                transmittance = asfloat(0x7fc00000u);
                return false;
            }
            [loop] while (target < budget)
            {
                float candidate = t + target/rate;
#ifndef GPIS_JOINT
                grid.cell = clamp(unifiedCellAfterJump(grid,candidate),lower,upper);
                UnifiedFieldCell cell = loadUnifiedCell(grid);
#endif
                float3 f = saturate(grid.p-float3(grid.cell)+candidate*grid.indexDir);
                UnifiedFieldSample p = cell.evaluate(f);
                float sigma = p.value.y, ell = p.value.z, q = p.value.x/sigma;
                float2 deriv = p.rayDerivative(grid.indexDir).xy;
#ifdef GPIS_JOINT
                float sn, cs;
                sincos(p.angle.x, sn, cs);
                float rot = dot(p.angle.yzw, grid.indexDir);
                float rayEll = rsqrt(cs*cs/(ell*ell) + sn*sn/(p.value.w*p.value.w) + rot*rot);
#elif defined(GPIS_WEAVE)
                // The directional slope variance is reduced by |Dd|^2.
                // The isotropic positive-part expectation still bounds it
                // by convexity because all singular values of D are <= 1.
                float rayEll = ell / length(weaveMetric() * direction);
#else
                float rayEll = ell;
#endif
                float u = (q*deriv.y-deriv.x)*(rayEll/sigma);
                float area = u < -2.5f ? statTailMoments(u).x : u*statCdf(u)+statPdf(u);
                float probability = (statHazard(q)*area/rayEll)/rate;
                if (!(probability >= 0.f && probability <= 1.f))
                {
                    transmittance = asfloat(0x7fc00000u);
                    return false;
                }
                if (draw(state) < probability)
                {
                    transmittance = 0.f;
                    if (shadow) return true;
                    event.distance = span.x + candidate;
                    float3 dMu = float3(p.dx.x,p.dy.x,p.dz.x);
                    float3 dSigma = float3(p.dx.y,p.dy.y,p.dz.y);
                    event.m = ((dMu-q*dSigma)/grid.voxelWidth)*(ell/sigma);
                    event.area = area;
                    event.material.objectIndex = id;
                    event.material.indexPoint = grid.p + candidate*grid.indexDir;
                    event.material.localEll = ell;
#ifdef GPIS_JOINT
                    event.m = ((dMu-q*dSigma)/grid.voxelWidth)*(rayEll/sigma);
                    event.material.mean = p.value.x;
                    event.material.meanGradient = dMu / grid.voxelWidth;
                    event.material.localEll = rayEll;
                    event.angleGrad = p.angle.yzw / grid.voxelWidth;
                    event.sigmaGrad = dSigma / grid.voxelWidth;
                    event.lengths = p.value.zw;
#elif defined(GPIS_WEAVE)
                    event.material.mean = p.value.x;
                    event.material.meanGradient = dMu / grid.voxelWidth;
#endif
                    return true;
                }
                target -= log(draw(state));
            }
            target -= budget;
#else
            [loop] while (integrate || target < budget)
            {
                float lo = t, hi = end, candidate = t;
                if (!integrate)
                {
                    // Reconstruct the whole cell interval even if a previous
                    // proposal in this same interval was a null collision.
                    candidate = t + target/rate;
                    grid.cell = clamp(unifiedCellAfterJump(grid,candidate),lower,upper);
                    float3 back = nextVoxelFaces(grid.cell-grid.step,grid.step,grid.p,grid.invD);
                    float3 front = grid.nextFaces();
                    [unroll] for (int k=0; k<3; ++k)
                        if (grid.step[k] != 0) lo = max(lo,back[k]);
                    hi = min(hi,min(front.x,min(front.y,front.z)));
                }
                UnifiedFieldCell cell = loadUnifiedCell(grid);
                float3 f = saturate(grid.p-float3(grid.cell)+(.5f*(lo+hi))*grid.indexDir);
                UnifiedFieldSample p = cell.evaluate(f);
                MacroSegment s;
                if (hi > lo && macroSegment(p,-direction,grid.voxelWidth,hi-lo,macroCellFloor(cell),s))
                {
                    bool accepted = false;
                    float localTau = target;
                    if (integrate)
                    {
                        if (shadow) transmittance *= exp(-s.tau);
                        else if (target < s.tau) accepted = true;
                        else target -= s.tau;
                    }
                    else
                    {
                        // Thin against the segment-average rate. A linear
                        // fraction of distance here is a linear fraction of
                        // optical depth. Invert it once at the accepted event
                        // to restore the original nonuniform depth profile.
                        float probability = s.tau / (rate*(hi-lo));
                        if (probability > 1.0001f)
                        {
                            // Expose any invalid bound instead of silently
                            // clamping a biased estimate.
                            transmittance = asfloat(0x7fc00000u);
                            return false;
                        }
                        probability = min(1.f,probability);
                        if (shadow) transmittance *= 1.f-probability;
                        else if (draw(state) < probability)
                        {
                            accepted = true;
                            localTau = s.tau*saturate((candidate-lo)/(hi-lo));
                        }
                    }
                    if (accepted)
                    {
                        float at = lerp(lo,hi,s.eventFraction(localTau));
                        event.distance = span.x + at;
                        event.m = s.m;
                        event.area = s.area;
                        event.material.objectIndex = id;
                        event.material.indexPoint = grid.p + at*grid.indexDir;
                        event.material.localEll = p.value.z;
                        return true;
                    }
                    if (shadow && transmittance < 1.523e-8f)
                    {
                        transmittance = 0.f;
                        return false;
                    }
                }
                if (integrate) break;
                target -= log(draw(state));
            }
            if (!integrate) target -= budget;
#endif
            t = end;
        }
    }
    return false;
}
