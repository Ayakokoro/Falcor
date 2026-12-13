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

#if USE_COAST_MESH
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

// Both PLY files bound the same dielectric. Use the winding for the medium
// transition and interpolated normals for shading, including at the bottom.
float scatterOcean(OceanHit hit, float3 wi, float u, out float3 origin, out float3 direction)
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

    float3 ns = a.normal * (1 - hit.uv.x - hit.uv.y) + b.normal * hit.uv.x + c.normal * hit.uv.y;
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
    direction = normalize(reflected ? mirror : transmitted);
    float3 p = a.position + (ab * hit.uv.x + ac * hit.uv.y);
    origin = computeRayOrigin(p, reflected ? ng : -ng);
    // Fresnel cancels against branch selection. Radiance changes by eta^2.
    return reflected ? 1.f : eta * eta;
}
