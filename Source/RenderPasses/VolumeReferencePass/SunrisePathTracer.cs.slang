#include "../LatticeGPIS/GPISCameraRay.slang"
#include "../LatticeGPIS/SdfField.slang"
#include "../LatticeGPIS/DensityClipmap.slang"
import Utils.Color.ColorHelpers;
import Utils.Math.MathHelpers;
#include "../LatticeGPIS/MeshSurfaceUV.slang"

struct ReferenceParameters
{
    float3 gCameraPosition, gCameraU, gCameraV, gCameraW;
    float3 gSunDirection, gSunIrradiance, gCloudColor;
    float gSunSkyScale, gExtinction, gFogDistance;
    uint2 gFrameDim;
    uint gSeed, gRouletteStart, gCloudOpacityOnly;
};
uniform ReferenceParameters CB;
#include "../LatticeGPIS/SunriseLighting.slang"
RWTexture2D<float4> gOutput;

float draw(inout uint state)
{
    state += 0x9e3779b9u;
    return (float(latticeHash(state) >> 9) + .5f) / 8388608.f;
}

struct TerrainHit
{
    float t;
    uint face;
    float2 bary;
};

// Traverse the same BVH as meshSurfaceUV, intersecting the triangles directly.
bool terrain<let shadow : bool>(float3 origin, float3 dir, out TerrainHit hit)
{
    hit = {};
    hit.t = 1.e30f;
    uint stack[32];
    uint top = 0, nodeID = 0;
    float3 inv = 1.f / select(abs(dir) > 1.e-20f, dir, float3(1.e-20f));
    [loop] for (;;)
    {
        SurfaceUVNode node = gSurfaceUVNodes[nodeID];
        float3 a = (node.lower - origin) * inv, b = (node.upper - origin) * inv;
        float3 lo = min(a, b), hi = max(a, b);
        if (max(max(lo.x, lo.y), max(0.f, lo.z)) <= min(min(hi.x, hi.y), min(hit.t, hi.z)))
        {
            if (node.count == 0)
            {
                stack[top++] = node.first;
                ++nodeID;
                continue;
            }
            [loop] for (uint i = 0; i < node.count; ++i)
            {
                SurfaceUVTriangle tri = gSurfaceUVTriangles[node.first + i];
                float3 p = cross(dir, tri.ac.xyz);
                float det = dot(tri.ab.xyz, p);
                if (det == 0.f) continue;
                float3 s = origin - tri.a.xyz;
                float3 q = cross(s, tri.ab.xyz);
                float2 uv = float2(dot(s, p), dot(dir, q)) / det;
                if (any(uv < 0.f) || uv.x + uv.y > 1.f) continue;
                float t = dot(tri.ac.xyz, q) / det;
                if (t > 1.e-6f && t < hit.t)
                {
                    hit.t = t;
                    hit.bary = uv;
                    hit.face = node.first + i;
                    if (shadow) return true;
                }
            }
        }
        if (top == 0) break;
        nodeID = stack[--top];
    }
    return hit.t < 1.e30f;
}

#if GPIS_MESH_CLIPMAP
// Match loadUnifiedCell's transition faces and interpolation order. In the
// density-first atlas channel Y stores raw density, never the GP amplitude.
float clipmapDensity(float3 point)
{
    int level = gField.clipFirstLevel;
    int width = gField.clipResolution - 1;
    [loop] while (level < gField.clipCount - 1)
    {
        float4 bounds = gField.clipLevels[level];
        if (all(point >= bounds.xyz) && all(point <= bounds.xyz + width * bounds.w)) break;
        ++level;
    }
    float4 layout = gField.clipLevels[level];
    float3 index = clamp((point - layout.xyz) / layout.w, float3(0.f), float3(width));
    int3 cell = min(int3(floor(index)), int3(width - 1));
    float3 f = index - float3(cell);
    bool transition = level < gField.clipCount - 1 && (any(cell == 0) || any(cell == width - 1));
    int3 parentOffset = 0;
    if (transition)
    {
        float4 coarse = gField.clipLevels[level + 1];
        parentOffset = int3(round((layout.xyz - coarse.xyz) / coarse.w));
    }
    float rho[8];
    [unroll] for (int j = 0; j < 8; ++j)
    {
        int3 node = cell + int3(j & 1, (j >> 1) & 1, j >> 2);
        rho[j] = transition ? clipTransitionNode(level, node, parentOffset).y : clipNode(level, node).y;
    }
    float xy0 = lerp(lerp(rho[0], rho[1], f.x), lerp(rho[2], rho[3], f.x), f.y);
    float xy1 = lerp(lerp(rho[4], rho[5], f.x), lerp(rho[6], rho[7], f.x), f.y);
    return lerp(xy0, xy1, f.z);
}
#endif

// Delta tracking samples a real collision before the next triangle. On
// shadow segments ratio tracking estimates transmittance with the same majorant.
float medium<let shadow : bool>(float3 origin, float3 dir, inout uint state, inout float limit)
{
    float2 span = float2(0.f, limit);
#if GPIS_MESH_CLIPMAP
    if (CB.gExtinction == 0.f || gDensity.maxDensity == 0.f) return 1.f;
    // Interpolation spreads support beyond the source VDB. Allow for a parent
    // transition sample and a child interpolation, then clip to the world cube.
    float halo = 2.f * gField.clipLevels[gField.clipCount - 1].w;
    float3 lo = max(gField.boundsMin, gDensity.boundsMin - halo);
    float3 hi = min(gField.boundsMax, gDensity.boundsMax + halo);
    if (!densitySlab(origin, dir, lo, hi, span)) return 1.f;
#else
    if (CB.gExtinction == 0.f || !densityRaySpan(origin, dir, span)) return 1.f;
    float3 o = mul((float3x3)gDensity.worldToIndex, origin - gDensity.worldOrigin);
    float3 d = mul((float3x3)gDensity.worldToIndex, dir);
#endif
    // All resampling uses convex weights, so the native maximum remains a majorant.
    float meanStep = 1.f / (CB.gExtinction * gDensity.maxDensity);
    float t = span.x;
    float transmittance = 1.f;
    [loop] for (;;)
    {
        t -= log(draw(state)) * meanStep;
        if (t >= span.y) return transmittance;
#if GPIS_MESH_CLIPMAP
        float accept = saturate(clipmapDensity(origin + dir * t) / gDensity.maxDensity);
#else
        float3 uvw = (o + d * t + .5f) / (gDensity.indexMax + 1.f);
        float accept = saturate(gDensity.clipValues.SampleLevel(gMeshSampler, uvw, 0.f) / gDensity.maxDensity);
#endif
        if (shadow)
        {
            transmittance *= 1.f - accept;
            if (transmittance == 0.f) return 0.f;
        }
        else if (draw(state) < accept)
        {
            limit = t;
            return 0.f;
        }
    }
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= CB.gFrameDim)) return;
    uint seed;
    float3 ray = gpisCameraRay(tid.xy, CB.gFrameDim, CB.gSeed, CB.gCameraU, CB.gCameraV, CB.gCameraW, seed);
    float pixelAngle = 2.f * max(length(CB.gCameraU) / CB.gFrameDim.x, length(CB.gCameraV) / CB.gFrameDim.y) / length(ray);
    float3 origin = CB.gCameraPosition, dir = normalize(ray);
    if (CB.gCloudOpacityOnly != 0u)
    {
        // Full camera chord through the clouds. Match the white primary hit
        // mask of a cloud-only GPIS, with no terrain, lighting or scattering.
        uint state = latticeHash(seed ^ 0x8da6b343u);
        float limit = 1.e30f;
        bool hit = medium<false>(origin, dir, state, limit) == 0.f;
        gOutput[tid.xy] = hit ? float4(1.f, 1.f, 1.f, limit) : float4(0.f, 0.f, 0.f, -1.f);
        return;
    }
    float3 radiance = 0.f, throughput = 1.f;
    float pathLength = 0.f;
    [loop] for (uint bounce = 0; bounce <= 20; ++bounce)
    {
        uint state = latticeHash(seed ^ (0x8da6b343u * (bounce + 1u)));
        if (bounce >= CB.gRouletteStart)
        {
            float survive = clamp(luminance(throughput), .05f, .95f);
            if (draw(state) >= survive) break;
            throughput /= survive;
        }
        TerrainHit hit;
        bool surface = terrain<false>(origin, dir, hit);
        float distance = hit.t;
        bool scatter = medium<false>(origin, dir, state, distance) == 0.f;
        if (!scatter && !surface)
        {
            float3 light = bounce == 0 ? sunriseBackground(dir) : sunriseIndirect(dir, saturate(.5f + .5f * dir.y));
            radiance += throughput * light;
            break;
        }
        if (bounce == 0) sunriseHaze(dir, distance, CB.gFogDistance, radiance, throughput);
        origin += dir * distance;
        pathLength += distance;
        float factor;
        float u = draw(state);
        float v = draw(state);
        if (scatter)
        {
            throughput *= CB.gCloudColor;
            factor = 0.07957747155f; // isotropic phase 1/(4 pi)
            float y = 1.f - 2.f * u;
            float r = sqrt(saturate(1.f - y*y));
            dir = float3(r * cos(6.283185307f * v), y, r * sin(6.283185307f * v));
        }
        else
        {
            SurfaceUVTriangle tri = gSurfaceUVTriangles[hit.face];
            float3 n = normalize(cross(tri.ab.xyz, tri.ac.xyz));
            if (dot(dir, n) > 0.f) n = -n;
            throughput *= sampleMeshAlbedo(triangleUV(tri, hit.bary), dir, n, pathLength * pixelAngle);
            factor = saturate(dot(n, CB.gSunDirection)) * 0.31830988618f;
            origin += n * 1.e-5f;
            float pdf;
            float3 local = sample_cosine_hemisphere_concentric(float2(u, v), pdf);
            float3 x, y;
            branchlessONB(n, x, y);
            dir = normalize(x * local.x + y * local.y + n * local.z);
        }
        if (factor > 0.f && !terrain<true>(origin, CB.gSunDirection, hit))
        {
            float limit = 1.e30f;
            float visibility = medium<true>(origin, CB.gSunDirection, state, limit);
            radiance += throughput * CB.gSunIrradiance * (factor * visibility);
        }
    }
    gOutput[tid.xy] = float4(radiance, 1.f);
}
