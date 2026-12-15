// Delta tracking on the same piecewise optical depth as the integral baseline.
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
// part across brick and object boundaries. For a shadow ray multiply the
// null weights (ratio tracking) instead of drawing acceptance decisions.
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
            bool integrate = rate < 0.f;
            int3 lower = grid.cell & -4;
            int3 upper = min(lower+3,clipCellCount(id)-1);
            ClipRayGrid last = grid;
            // Integrate one cell at a time only in flagged bricks.
            if (!integrate) last.cell = lower + max(grid.step,0)*(upper-lower);
            float3 edges = last.nextFaces();
            float end = min(lengthInBox,min(edges.x,min(edges.y,edges.z)));
            float budget = rate * (end-t);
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
                if (hi > lo && macroSegment(p,-direction,grid.voxelWidth,hi-lo,s))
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
            t = end;
        }
    }
    return false;
}
