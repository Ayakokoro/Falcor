#pragma once

#include "VisibleShading.slang"
typedef VisibleSurfaceBRDF RayMarchingSurface;

#if !defined(HOST_CODE)
// This conditional visibility estimate uses the incident direction only.
// Interpolate the two areas separately, then divide. Coverage uses a different
// denominator (the ellipsoid projection) and is already sampled by the path.
float projectedAreaVisibility(ProjectionAreaFunc visible, ProjectionAreaFunc total, float3 incident)
{
    float denominator = total.calc(incident);
    return denominator > 0.f ? saturate(visible.calc(incident) / denominator) : 1.f;
}

// Shared by scene rendering and the isolated-node Inspector. The surface
// result already includes the incident cosine; coverage is applied by callers.
float3 evalRayMarchingSurface(RayMarchingSurface surface, float3 l, float3 v, float3 h,
    bool checkVisibility, uint visibilityMode, bool masksAvailable, VisibilityMaskPair pair)
{
#if CHECK_VISIBILITY
    if (checkVisibility)
    {
        if (visibilityMode == 1 && masksAvailable)
            return surface.evalVisible(l, v, h, pair);
    }
#endif
    return surface.eval(l, v, h);
}
#endif
