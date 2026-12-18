// The target shape is the zero set of max(y, -0.02 - y), clipped to the
// original print rectangle. There is no random displacement or normal.
#include "GPISCameraRay.slang"

struct Params
{
    uint2 gFrameDim;
    int2 gPanelSize;
    float3 gCameraPosition, gCameraU, gCameraV, gCameraW;
    uint gSeed;
    float gBeta;
    float3 gSunDirection, gSunIrradiance;
    uint gPrimaryAlbedo, gPrimaryDistance;
};
uniform Params CB;
Texture2D<float4> gAtlas;
RWTexture2D<float4> gOutput;

bool intersectWeave(float3 origin, float3 dir, out float t, out float3 normal)
{
    const float3 lo = float3(-1.f, -.02f, -.625f);
    const float3 hi = float3(1.f, 0.f, .625f);
    float t0 = -1.e30f, t1 = 1.e30f;
    float3 n0 = 0.f, n1 = 0.f;
    t = -1.f;
    normal = 0.f;
    [unroll] for (int axis = 0; axis < 3; ++axis)
    {
        if (abs(dir[axis]) < 1.e-12f)
        {
            if (origin[axis] < lo[axis] || origin[axis] > hi[axis]) return false;
            continue;
        }
        float a = (lo[axis] - origin[axis]) / dir[axis];
        float b = (hi[axis] - origin[axis]) / dir[axis];
        float3 n = 0.f;
        n[axis] = sign(dir[axis]);
        if (min(a, b) > t0)
        {
            t0 = min(a, b);
            n0 = -n;
        }
        if (max(a, b) < t1)
        {
            t1 = max(a, b);
            n1 = n;
        }
    }
    if (t1 < t0 || t1 <= 0.f) return false;
    t = t0 > 0.f ? t0 : t1;
    normal = t0 > 0.f ? n0 : n1;
    return true;
}

// Clamp within each panel before applying the panel offset. Load decodes
// sRGB, so all interpolation and angular mixing are in linear RGB.
float3 printPanel(float2 uv, int side)
{
    float2 tc = saturate(uv) * float2(CB.gPanelSize - 1);
    int2 a = int2(tc), b = min(a + 1, CB.gPanelSize - 1);
    a.x += side * CB.gPanelSize.x;
    b.x += side * CB.gPanelSize.x;
    float2 f = frac(tc);
    float3 row0 = lerp(gAtlas.Load(int3(a, 0)).rgb, gAtlas.Load(int3(b.x, a.y, 0)).rgb, f.x);
    float3 row1 = lerp(gAtlas.Load(int3(a.x, b.y, 0)).rgb, gAtlas.Load(int3(b, 0)).rgb, f.x);
    return lerp(row0, row1, f.y);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 pixel = tid.xy;
    if (any(pixel >= CB.gFrameDim)) return;
    uint state;
    float3 dir = normalize(gpisCameraRay(pixel, CB.gFrameDim, CB.gSeed, CB.gCameraU, CB.gCameraV, CB.gCameraW, state));
    float t;
    float3 n;
    if (!intersectWeave(CB.gCameraPosition, dir, t, n))
    {
        gOutput[pixel] = float4(0.f, 0.f, 0.f, CB.gPrimaryDistance != 0u ? -1.f : 0.f);
        return;
    }

    // The backing and edge ink is sRGB (18, 30, 67), independent of atlas LOD.
    float3 color = float3(.006048833f, .012983032f, .05612849f);
    if (n.y > 0.f)
    {
        float2 uv = (CB.gCameraPosition.xz + t * dir.xz) / float2(2.f, 1.25f) + .5f;
        // Use the direction towards the eye at this sample, including perspective.
        float p = .5f * (1.f + tanh(CB.gBeta * (-dir.x)));
        color = lerp(printPanel(uv, 0), printPanel(uv, 1), p);
    }
    if (CB.gPrimaryAlbedo == 0u)
        color *= CB.gSunIrradiance * (max(0.f, dot(n, CB.gSunDirection)) * .31830988618f);
    gOutput[pixel] = float4(color, CB.gPrimaryDistance != 0u ? t : 1.f);
}
