// One cached, direction-independent rate for each 4^3 brick.
StructuredBuffer<float> gMajorants;

float brickRate(int id, int3 cell)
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
            float end = min(lengthInBox,min(edges.x,min(edges.y,edges.z)));
            // The octree may now split a majorant brick into smaller regions.
            // Do not step over the start of a culled positive subregion.
            if (useTree && nextQuery > t) end = min(end, nextQuery);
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
                grid.cell = clamp(unifiedCellAfterJump(grid,candidate),lower,upper);
                UnifiedFieldCell cell = loadUnifiedCell(grid);
                float3 f = saturate(grid.p-float3(grid.cell)+candidate*grid.indexDir);
                UnifiedFieldSample p = cell.evaluate(f);
                float sigma = p.value.y, ell = p.value.z, q = p.value.x/sigma;
                float2 deriv = p.rayDerivative(grid.indexDir).xy;
                float u = (q*deriv.y-deriv.x)*(ell/sigma);
                float area = u < -2.5f ? statTailMoments(u).x : u*statCdf(u)+statPdf(u);
                float probability = (statHazard(q)*area/ell)/rate;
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
