#pragma once

#include "VisibleShading.slang"
typedef VisibleTEBSDF RayMarchingBSDF;
typedef VisibleSurfaceBRDF RayMarchingSurface;

#if !defined(HOST_CODE)
// Shared by scene rendering and the isolated-node Inspector. The surface
// result already includes the incident cosine; coverage is applied by callers.
float3 evalRayMarchingSurface(RayMarchingBSDF bsdf, float3 l, float3 v, float3 h,
    bool checkVisibility, uint visibilityMode, bool masksAvailable, VisibilityMaskPair pair)
{
#if CHECK_VISIBILITY
    if (checkVisibility)
    {
        if (visibilityMode == 1 && masksAvailable)
            return bsdf.surface.evalVisible(l, v, h, pair);
    }
#endif
    return bsdf.surface.eval(l, v, h);
}
#endif
