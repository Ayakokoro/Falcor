#pragma once

import Rendering.Materials.Fresnel;
import Utils.Geometry.GeometryHelpers;

// DXR instance IDs have 24 bits. Keep this tag out of the voxel ID range.
static const uint kOceanInstance = 0xffffffffu;
static const uint kCoastInstance = 0xfffffffeu;
static const uint kWaterMask = 1u;
static const uint kCoastMask = 2u;

struct OceanVertex
{
    float3 position;
    float3 normal;
};

struct OceanHit
{
    float t;
    uint triangle;
    float2 uv;
};

RaytracingAccelerationStructure oceanAS;
StructuredBuffer<OceanVertex> oceanVertices;
StructuredBuffer<uint3> oceanIndices;

// The water boundary and opaque coast share a TLAS. Retain a global
// triangle index so the nearest mesh hit can be reused across null events.
OceanHit intersectMesh(RayDesc ray, uint mask)
{
    OceanHit hit = {};
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(oceanAS, RAY_FLAG_NONE, mask, ray);
    while (query.Proceed()) {}
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hit.t = query.CommittedRayT();
        hit.triangle = query.CommittedPrimitiveIndex();
#if USE_COAST_MESH
        if (query.CommittedInstanceID() == 1u) hit.triangle += coastFirstTriangle;
#endif
        hit.uv = query.CommittedTriangleBarycentrics();
    }
    return hit;
}

// The two osOcean tiles overlap along a strip. Both describe the same
// medium. Keep the original ray parameter and skip redundant entries/exits
// so the seam contributes neither extra Fresnel events nor lost water depth.
OceanHit intersectBoundary(RayDesc ray, uint mask, bool submerged)
{
    OceanHit hit = intersectMesh(ray, mask);
    if (oceanSigmaA.x == 0.f) return hit;
    [loop]
    while (hit.t > 0.f)
    {
#if USE_COAST_MESH
        if (hit.triangle >= coastFirstTriangle) break;
#endif
        uint3 index = oceanIndices[hit.triangle];
        float3 a = oceanVertices[index.x].position;
        float3 ng = cross(oceanVertices[index.y].position - a, oceanVertices[index.z].position - a);
        bool entering = dot(ray.Direction, ng) < 0.f;
        if (entering != submerged) break;
        ray.TMin = asfloat(asuint(hit.t) + 1u);
        if (ray.TMin >= ray.TMax) return (OceanHit)0;
        hit = intersectMesh(ray, mask);
    }
    return hit;
}

#if USE_COAST_MESH
struct CoastMaterial
{
    float3 albedo;
    uint endTriangle;
    uint firstTriangle;
    uint colorOffset;
    uint tileSide;
    uint pad;
};

StructuredBuffer<CoastMaterial> coastMaterials;
StructuredBuffer<float3> coastColors;

float3 sampleQuadColor(CoastMaterial surface, OceanHit hit)
{
    uint tri = hit.triangle - surface.firstTriangle;
    uint side = surface.tileSide;
    uint offset = surface.colorOffset + (tri >> 1) * side * side;
    if (side == 1) return coastColors[offset];
    // UV triangles (00, 10, 11) and (00, 11, 01).
    float2 b = hit.uv;
    float2 uv = (tri & 1u) == 0 ? float2(b.x + b.y, b.y) : float2(b.x, b.x + b.y);
    float2 p = clamp(uv * float(side) - 0.5f, 0.f, float(side - 1));
    uint2 lo = uint2(p);
    uint2 hi = min(lo + 1u, side - 1u);
    float2 t = frac(p);
    uint row0 = offset + lo.y * side;
    uint row1 = offset + hi.y * side;
    return lerp(lerp(coastColors[row0 + lo.x], coastColors[row0 + hi.x], t.x),
                lerp(coastColors[row1 + lo.x], coastColors[row1 + hi.x], t.x), t.y);
}

float3 coastAlbedo(OceanHit hit, float worldY)
{
    // Global triangle IDs increase in manifest order, including the water prefix.
    for (uint i = 0; i < coastMaterialCount; ++i)
    {
        CoastMaterial surface = coastMaterials[i];
        if (hit.triangle < surface.endTriangle)
        {
            // Shift the transition uphill without changing its width or the ground geometry.
            float blendY = worldY - terrainBlendOffset;
            if (surface.tileSide == 0 || (terrainHeightBlend && blendY <= 100.f))
                return surface.albedo;
            float3 color = sampleQuadColor(surface, hit);
            if (!terrainHeightBlend || blendY >= 1000.f) return color;
            // Use the actual ground intersection, including after refraction.
            return lerp(surface.albedo, color, smoothstep(100.f, 1000.f, blendY));
        }
    }
    return 0.f;
}

struct CoastPoint
{
    float3 p;
    float3 ng;
    float3 ns;
};

CoastPoint coastPoint(OceanHit hit, float3 view)
{
    uint3 indices = oceanIndices[hit.triangle];
    OceanVertex a = oceanVertices[indices.x];
    OceanVertex b = oceanVertices[indices.y];
    OceanVertex c = oceanVertices[indices.z];
    float3 ab = b.position - a.position;
    float3 ac = c.position - a.position;
    CoastPoint pt;
    pt.p = a.position + (ab * hit.uv.x + ac * hit.uv.y);
    pt.ng = normalize(cross(ab, ac));
    if (dot(pt.ng, view) < 0.f) pt.ng = -pt.ng;
    float3 n = a.normal * (1.f - hit.uv.x - hit.uv.y) + b.normal * hit.uv.x + c.normal * hit.uv.y;
    pt.ns = dot(n, n) > 1e-12f ? normalize(n) : pt.ng;
    if (dot(pt.ns, pt.ng) < 0.f) pt.ns = -pt.ns;
    if (dot(pt.ns, view) <= 0.f) pt.ns = pt.ng;
    return pt;
}
#endif

float oceanDirections(float3 wi, float3 n, float eta, out float3 mirror, out float3 transmitted)
{
    float cosI = saturate(-dot(wi, n));
    float cosT;
    float fresnel = evalFresnelDielectric(eta, cosI, cosT);
    mirror = reflect(wi, n);
    transmitted = eta * wi + (eta * cosI - cosT) * n;
    return cosT == 0 ? 1.f : fresnel;
}

// Both PLYs contain bottom and side faces. Only steepen the upper waves.
// Modify each vertex before interpolation, matching the PBRT mesh adapter.
float3 waveNormal(OceanVertex vertex)
{
    float3 n = vertex.normal;
    if (oceanSlope.x != 1.f && vertex.position.y > oceanSlope.z && n.y > oceanSlope.y * length(n))
        n = normalize(n * float3(oceanSlope.x, 1.f, oceanSlope.x));
    return n;
}

float3 waterTransmittance(float distance)
{
    return exp(-oceanSigmaA * max(distance, 0.f));
}

// Direct lighting uses straight shadow rays. An underwater connection ends
// at the first water boundary or at the light, whichever comes first.
float3 waterLightTransmittance(float3 origin, float3 direction, float distance)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.f;
    ray.TMax = distance < 0.f ? 3.402823466e38f : distance;
    OceanHit boundary = intersectBoundary(ray, kWaterMask, true);
    return waterTransmittance(boundary.t > 0.f ? boundary.t : ray.TMax);
}

// Both PLY files bound the same dielectric. Use the winding for the medium
// transition and interpolated normals for shading, including at the bottom.
float scatterOcean(OceanHit hit, float3 wi, float u, out float3 origin, out float3 direction, out bool absorbing)
{
    uint3 indices = oceanIndices[hit.triangle];
    OceanVertex a = oceanVertices[indices.x];
    OceanVertex b = oceanVertices[indices.y];
    OceanVertex c = oceanVertices[indices.z];
    float3 ab = b.position - a.position;
    float3 ac = c.position - a.position;
    float3 ng = normalize(cross(ab, ac));
    bool entering = dot(wi, ng) < 0;
    float eta = entering ? rcp(oceanIor) : oceanIor;
    if (!entering) ng = -ng;

    float3 ns = waveNormal(a) * (1 - hit.uv.x - hit.uv.y) + waveNormal(b) * hit.uv.x + waveNormal(c) * hit.uv.y;
    ns = dot(ns, ns) > 1e-12f ? normalize(ns) : ng;
    if (dot(ns, ng) < 0) ns = -ns;
    if (dot(wi, ns) >= 0) ns = ng;
    // Choose a normal that keeps both lobes in their geometric hemispheres
    // before sampling, so the Fresnel probability is independent of the draw.
    float3 mirror, transmitted;
    float fresnel = oceanDirections(wi, ns, eta, mirror, transmitted);
    if (dot(mirror, ng) <= 0 || (fresnel < 1 && dot(transmitted, ng) >= 0))
        fresnel = oceanDirections(wi, ng, eta, mirror, transmitted);
    bool reflected = u < fresnel || fresnel >= 1;
    // Reflection (including total internal reflection) stays on the incident side.
    absorbing = oceanSigmaA.x > 0.f && (reflected ? !entering : entering);
    direction = normalize(reflected ? mirror : transmitted);
    float3 p = a.position + (ab * hit.uv.x + ac * hit.uv.y);
    origin = computeRayOrigin(p, reflected ? ng : -ng);
    // Fresnel cancels against branch selection. Radiance changes by eta^2.
    return reflected ? 1.f : eta * eta;
}
