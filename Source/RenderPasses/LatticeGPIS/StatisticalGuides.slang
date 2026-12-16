// A deterministic auxiliary camera flight. Only the spatial filter consumes
// these statistics. The noise lattice, cubic roots and lighting are unchanged.
RWTexture2D<float4> statDepth0, statDepth1, statNormal, statDiag, statCross;

#include "Macrofacet.slang"

struct StatisticalRay
{
    float3 view, halfVector;
    float depthScale, depthOffset;
    float transmission, key;
    float4 bins0, bins1;
    float3 normal, diag, crossMoments;

    [mutating]
    void record(float t, float weight, float3 mean, float3 second, float3 offDiag, float response)
    {
        // Tent splatting into a shared camera-depth coordinate prevents
        // artificial edges when a smooth surface crosses a bin boundary.
        float bin = clamp(t * depthScale + depthOffset, 0.f, 7.f);
        bins0 += weight * saturate(1.f - abs(bin - float4(0,1,2,3)));
        bins1 += weight * saturate(1.f - abs(bin - float4(4,5,6,7)));
        normal += weight * mean;
        diag += weight * second;
        crossMoments += weight * offDiag;
        key += weight * response;
    }

    [mutating]
    void integrate(UnifiedFieldSample p, float voxel, float width, float t, float roughness, float positiveFloor)
    {
        MacroSegment segment;
        if (!macroSegment(p, view, voxel, width, positiveFloor, segment)) return;
        float3 m = segment.m;
        float u = segment.u, cdf = segment.cdf, area = segment.area, tau = segment.tau;
        float after = transmission * exp(-clamp(tau, 0.f, 80.f));
        float weight = transmission - after;
        transmission = after;
        if (!(weight > 0.f)) return;

        // Moments of G under visible weighting max(v.G,0). Replace |G|
        // by its RMS to estimate unit-normal moments with trace(E[nn'])=1.
        float b = u + cdf / area;
        float axialVar = u > 20.f ? 1.f - rcp(u*u) : saturate(2.f + b*(u-b));
        float3 mean = m + (b-u)*view;
        float inv = rcp(dot(mean,mean) + 2.f + axialVar);
        float3 d = (mean*mean + 1.f + (axialVar-1.f)*view*view) * inv;
        float3 c = (mean.xxy*mean.yzz + (axialVar-1.f)*view.xxy*view.yzz) * inv;
        float response = 0.f;
#if GPIS_SDF_SUN
        if (dot(halfVector,halfVector) > 0.f)
            response = statKeyResponse(m, halfVector, area, roughness);
#endif
        record(t, weight, mean*sqrt(inv), d, c, response);
    }

    [mutating]
    void walk(int id, float2 span)
    {
        if (!(span.x < span.y)) return;
        float3 dir = -view;
        float limit = span.y - span.x;
        ClipRayGrid grid = beginClipRayGrid(CB.gCameraPosition + span.x*dir, dir, 0.f, limit, id);
        float t = 0.f, nextQuery = 0.f;
        bool tree = CB.gFieldBandSigma > 0.f && gField.octreeNodeCount != 0u;
        [loop] while (t < limit && transmission > 1.e-5f)
        {
            if (tree && t >= nextQuery)
            {
                float end;
                float side = unifiedOctreeRegion(grid, end);
                nextQuery = end;
                // Only positive regions are empty for this hazard model.
                if (side > 0.f && end > t)
                {
                    t = end;
                    if (t >= limit) break;
                    grid.cell = unifiedCellAfterJump(grid, t);
                    continue;
                }
            }
            float3 edges = grid.nextFaces();
            float end = min(limit, min(edges.x, min(edges.y, edges.z)));
            if (end > t)
            {
                UnifiedFieldCell cell = loadUnifiedCell(grid);
                float mid = .5f * (t + end);
                float3 f = saturate(grid.p - float3(grid.cell) + mid*grid.indexDir);
                float positiveFloor = macroCellFloor(cell);
                if (positiveFloor <= 6.f)
                    integrate(cell.evaluate(f), grid.voxelWidth, end - t, span.x + mid, gField.objectColor[id].w, positiveFloor);
                t = end;
            }
            if (t >= limit) break;
            [unroll] for (int k = 0; k < 3; ++k)
                if (edges[k] <= t) grid.cell[k] += grid.step[k];
        }
    }
};



[numthreads(8,8,1)]
void statisticalGuides(uint3 tid : SV_DispatchThreadID)
{
    uint2 pixel = tid.xy;
    if (any(pixel >= CB.gFrameDim)) return;
    float2 ndc = (float2(pixel) + .5f) / float2(CB.gFrameDim) * 2.f - 1.f;
    float3 dir = normalize(CB.gCameraW + ndc.x*CB.gCameraU - ndc.y*CB.gCameraV);
    float ground = -1.f;
#ifdef GPIS_SDF_GROUND
    ground = groundDistance(CB.gCameraPosition, dir);
#endif
    float limit = ground > 0.f ? ground : 1.e30f;
    float3 forward = normalize(CB.gCameraW);
    float extent = max(1.e-6f, dot(abs(forward), gField.boundsMax - gField.boundsMin));
    float center = dot(forward, .5f*(gField.boundsMin + gField.boundsMax) - CB.gCameraPosition);
    StatisticalRay ray = {};
    ray.view = -dir;
    ray.depthScale = dot(dir, forward)*8.f/extent;
    ray.depthOffset = 3.5f - center*8.f/extent;
    ray.transmission = 1.f;
#if GPIS_SDF_SUN
    float3 halfDir = CB.gSunDirection - dir;
    if (dot(halfDir,halfDir) > 1.e-10f) ray.halfVector = normalize(halfDir);
#endif
    // Tabulated scenes contain at most two disjoint boxes.
    float2 a = statSpan(0, CB.gCameraPosition, dir, limit), b = statSpan(1, CB.gCameraPosition, dir, limit);
    bool swapOrder = b.x < a.x;
    [loop] for (int i = 0; i < int(gField.objectCount); ++i)
    {
        int id = swapOrder ? 1-i : i;
        ray.walk(id, id == 0 ? a : b);
    }
    float inv = rcp(max(1.e-8f, 1.f - ray.transmission));
    statDepth0[pixel] = ray.bins0;
    statDepth1[pixel] = ray.bins1;
    statNormal[pixel] = float4(ray.normal * inv, log(1.f + ray.key));
    statDiag[pixel] = float4(ray.diag * inv, ground > 0.f ? ray.transmission : 0.f);
    statCross[pixel] = float4(ray.crossMoments * inv, ground > 0.f ? 0.f : ray.transmission);
}
