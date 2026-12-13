#pragma once

import Rendering.Materials.Fresnel;
import Utils.Geometry.GeometryHelpers;

// DXR instance IDs have 24 bits. Keep this tag out of the voxel ID range.
static const uint kOceanInstance = 0xffffffffu;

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

OceanHit intersectOcean(RayDesc ray)
{
    OceanHit hit = {};
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(oceanAS, RAY_FLAG_NONE, 255, ray);
    while (query.Proceed()) {}
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hit.t = query.CommittedRayT();
        hit.triangle = query.CommittedPrimitiveIndex();
        hit.uv = query.CommittedTriangleBarycentrics();
    }
    return hit;
}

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
