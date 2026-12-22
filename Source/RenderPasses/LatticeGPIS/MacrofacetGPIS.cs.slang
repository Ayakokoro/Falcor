// Volume path tracing of tabulated GPIS statistics. The grid-only includes
// expose the trilinear fields, DDA and octree without any noise lattice.
#define GPIS_GRID_ONLY 1
#define GPIS_MESH_CLIPMAP 1
#define GPIS_UNIFIED_FIELD 1
#ifndef MACRO_VDB
#define GPIS_TABULATED 1
#endif
#define GPIS_SDF_LOD 1
#define GPIS_BAKED_MATERIAL 1
#ifdef GPIS_JOINT
#define GPIS_GRADIENT_MOMENTS 1
#endif
import Utils.Color.ColorHelpers;
import Utils.Math.MathHelpers;
#ifdef MACRO_ENV
import Scene.Lights.EnvMap;
ParameterBlock<EnvMap> gSceneEnvMap;
#endif
#include "GPISCameraRay.slang"
#include "SdfField.slang"
#ifdef GPIS_JOINT
// Only Box-Muller and the local Gaussian gradient conditioner are used.
#include "LatticeNoise.slang"
#endif
#include "Intersection.slang"
#include "UnifiedGPIS.slang"
#include "GPISBSDF.slang"
#include "Macrofacet.slang"
#include "ShaderballLighting.slang"

struct Params
{
    uint2 gFrameDim;
    float3 gCameraPosition, gCameraU, gCameraV, gCameraW;
    uint gSeed;
    float gFieldBandSigma;
    float3 gSunDirection, gSunIrradiance;
#ifdef GPIS_VISIBILITY_PAIR
    float3 gProbeDirection;
#endif
    float gSunSkyScale;
    float3 gGroundAlbedo;
    float gGroundHalfExtent;
    uint gSdfPrimaryAlbedo, gUseRussianRoulette, gRussianRouletteStartBounce;
    uint gMaxBounces, gSdfDirectOnly, gPhase, gSdfPrimaryDistance, gVdbStepsPerCell, gSdfPrimaryNormals;
    float3 gSdfFixedAlbedo;
    uint gSdfFrostbiteDiffuse;
    float2 gSdfFixedRM;
};
uniform Params CB;
RWTexture2D<float4> gOutput;
#ifdef GPIS_VISIBILITY_PAIR
RWTexture2D<float4> gVisibilityPair, gCosinePair;
#endif
#ifdef MACRO_FIRST_HIT
RWTexture2D<float4> gFirstHit;
#endif
#ifdef MACRO_COVERAGE
RWTexture2D<float> gCoverage;
#endif

float draw(inout uint state)
{
    state += 0x9e3779b9u;
    return (float(latticeHash(state) >> 9) + .5f) / 8388608.f;
}

float2 normalPair(inout uint state)
{
    float radius = sqrt(-2.f*log(draw(state)));
    float angle = 6.28318530718f*draw(state);
    return radius * float2(cos(angle), sin(angle));
}

// Sample x>0 with density x phi(x-u)/A. For u>=0 the envelope in
// y=x-u is (u+max(y,0))*phi(y). For u<0 use a tilted Gamma(2,lambda).
float visibleAxis(float u, inout uint state)
{
    [loop] for (;;)
    {
        if (u >= 0.f)
        {
            float y;
            if (draw(state)*(u+.3989422804f) < u) y = normalPair(state).x;
            else y = sqrt(-2.f*log(draw(state)));
            if (draw(state)*(u+max(0.f,y)) < u+y) return u+y;
        }
        else
        {
            float rate = .5f*(sqrt(u*u+8.f)-u);
            float r = draw(state);
            float x = -log(r*draw(state)) / rate;
            float d = x - 2.f/rate;
            if (draw(state) < exp(-.5f*d*d)) return x;
        }
    }
}

float3 visibleNormal(float3 m, float3 v, inout uint state)
{
    float3 t, b;
    branchlessONB(v,t,b);
    float u = dot(m,v);
    float x = visibleAxis(u,state);
    float2 tangent = normalPair(state);
    return normalize(m + (x-u)*v + tangent.x*t + tangent.y*b);
}

struct Collision
{
#ifdef GPIS_JOINT_CLIP
    float3 entryNormal;
#endif
#ifdef GPIS_JOINT
    float3 angleGrad, sigmaGrad;
    float2 lengths;
#endif
    float distance;
    float3 m;
#if GPIS_SIGNED_PHASE
    float4 phase;
#endif
    float area;
    SdfMaterialHit material;
};

#ifdef GPIS_JOINT
// Local Gaussian law at F=0. Rotate two unit field values into the constrained
// total (-mu/sigma) and one independent scalar. Size bias only their combined
// projected gradient, then draw each conditional transverse pair once.
float3 sampleJointNormal(inout Collision hit, float3 v, inout uint state)
{
#ifdef GPIS_JOINT_CLIP
    if (any(hit.entryNormal != 0.f)) return hit.entryNormal;
#endif
    int3 cell = clamp(int3(floor(hit.material.indexPoint)), 0, int3(gJointShape) - 2);
    JointGeometry p = jointInterpolate(cell, saturate(hit.material.indexPoint - float3(cell)));
    float sn, cs;
    sincos(p.field.z, sn, cs);
    cs = max(0.f, cs);
    float sigma = p.field.y;
    float q = hit.material.mean / sigma;
    float3 axis = normalize(float3(cs/hit.lengths.x, sn/hit.lengths.y, dot(hit.angleGrad, v)));
    float u = dot(hit.m, v);
    float visible = visibleAxis(u, state);
    float2 a = normalPair(state);
    float3 z = float3(a, normalPair(state).x);
    z += axis * (visible - u - dot(axis, z));
    float2 unit = -q * float2(cs, sn) + z.z * float2(-sn, cs);
    float3 ds = latticeConditionedGradient(v, 0.f, z.x / hit.lengths.x, 1.f, p.shortQ.xyz,
                                           float3(p.shortQ.w, p.crossQ.xy), normalPair(state));
    float3 dl = latticeConditionedGradient(v, 0.f, z.y / hit.lengths.y, 1.f, p.longQ.xyz,
                                           float3(p.longQ.w, p.crossQ.zw), normalPair(state));
    hit.material.longValue = sigma * sn * unit.y;
    hit.material.longGradient = sigma * sn * dl + unit.y * (sn * hit.sigmaGrad + sigma * cs * hit.angleGrad);
    hit.material.residualGradient = -q * hit.sigmaGrad + sigma * (cs * ds + sn * dl + z.z * hit.angleGrad);
    return normalize(hit.material.meanGradient + hit.material.residualGradient);
}
#elif defined(GPIS_WEAVE)
// The visible-normal density includes the positive projected area. Draw
// the total gradient once, then sample the fold component conditioned on
// that total. The area factor depends only on the total and cancels in
// the conditional distribution. The two kernels have the same D.
float3 sampleWeaveNormal(inout Collision hit, float3 view, inout uint state)
{
    float3 q = weaveMetric() * view;
    float m = length(q);
    q /= m;
    float3 t, b;
    branchlessONB(q, t, b);
    float u = dot(hit.m, view) / m;
    float x = visibleAxis(u, state);
    float2 z = normalPair(state);
    float sd = gField.sigma0.Load(int4(0)) / hit.material.localEll;
    float3 g = sd * weaveMetric() * ((x - u) * q + z.x * t + z.y * b);
    float f = gWeave.dual != 0u ? weaveFoldFraction() : 1.f;
    uint aux = latticeHash(state ^ 0x6b09836bu);
    hit.material.residualGradient = g;
    hit.material.foldSlope = f * g.x + sd * sqrt(f * (1.f - f)) * normalPair(aux).x;
    return normalize(hit.material.meanGradient + g);
}
#endif

float3 sampleVisibleNormal(Collision hit, float3 view, inout uint state)
{
#if GPIS_SIGNED_PHASE
    // Sample the projected component in whitened coordinates, then map
    // both it and the two independent transverse components back together.
    float3 v = phaseGradientMap(hit.phase,view);
    float scale = length(v);
    float u = dot(hit.m,view)/scale;
    v /= scale;
    float3 t, b;
    branchlessONB(v,t,b);
    float x = visibleAxis(u,state);
    float2 tangent = normalPair(state);
    return normalize(hit.m + phaseGradientMap(hit.phase,(x-u)*v + tangent.x*t + tangent.y*b));
#else
    return visibleNormal(hit.m,view,state);
#endif
}

#ifdef MACRO_DELTA
#include "MacrofacetDelta.slang"
#else
// Both ray types integrate exactly the same local hazard. For free flights
// stop at a unit exponential threshold. For shadows accumulate optical depth
// up to an opaque cutoff (residual transmittance below 2e-8).
bool traceMedium(float3 origin, float3 direction, float limit, float target, bool shadow,
                 out float opticalDepth, out Collision event)
{
    event = {};
    opticalDepth = 0.f;
#if GPIS_TABULATED
    float2 a = statSpan(0, origin, direction, limit);
    float2 b = statSpan(1, origin, direction, limit);
    bool useTree = CB.gFieldBandSigma > 0.f && gField.octreeNodeCount != 0u;
    [loop] for (int i = 0; i < int(gField.objectCount); ++i)
    {
        int id = b.x < a.x ? 1-i : i;
        float2 span = id == 0 ? a : b;
        if (span.x >= span.y) continue;
#else
    {
        const int id = 0;
        float2 span = float2(0.f, limit);
        if (!clipBox(origin, direction, gField.boundsMin, gField.boundsMax, span) || span.x >= span.y) return false;
#endif
        float lengthInBox = span.y - span.x;
        ClipRayGrid grid = beginClipRayGrid(origin+span.x*direction, direction, 0.f, lengthInBox, id);
        float t = 0.f, nextQuery = 0.f;
        [loop] while (t < lengthInBox)
        {
#if GPIS_TABULATED
            if (useTree && t >= nextQuery)
            {
                float regionEnd;
                float side = unifiedOctreeRegion(grid, regionEnd);
                nextQuery = regionEnd;
                // Negative interiors are not empty in the exponential model.
                if (side > 0.f && regionEnd > t)
                {
                    t = regionEnd;
                    if (t >= lengthInBox) break;
                    grid.cell = unifiedCellAfterJump(grid,t);
                    continue;
                }
            }
#endif
            float3 edges = grid.nextFaces();
            float end = min(lengthInBox, min(edges.x,min(edges.y,edges.z)));
            if (end > t)
            {
                UnifiedFieldCell cell = loadUnifiedCell(grid);
#if GPIS_TABULATED
                float positiveFloor = macroCellFloor(cell);
                uint steps = positiveFloor <= 6.f ? 1u : 0u;
#else
                float positiveFloor = 0.f;
                // The trilinear interpolant of mu-6*sigma is nonnegative
                // throughout a cell when all eight corners are positive.
                bool active = false;
                [unroll] for (int j = 0; j < 8; ++j)
                    active = active || cell.nodes[j].x <= 6.f*cell.nodes[j].y;
                uint steps = active ? CB.gVdbStepsPerCell : 0u;
#endif
                [loop] for (uint j = 0; j < steps; ++j)
                {
                    float left = j == 0u ? t : lerp(t,end,float(j)/steps);
                    float right = j+1u == steps ? end : lerp(t,end,float(j+1u)/steps);
                    float3 f = saturate(grid.p-float3(grid.cell)+(.5f*(left+right))*grid.indexDir);
                    UnifiedFieldSample p = cell.evaluate(f);
                    MacroSegment s;
                    if (!macroSegment(p,-direction,grid.voxelWidth,right-left,positiveFloor,s)) continue;
                    if (opticalDepth + s.tau >= target)
                    {
                        if (shadow) return true;
                        float at = lerp(left,right,s.eventFraction(target-opticalDepth));
                        event.distance = span.x + at;
                        event.m = s.m;
#if GPIS_SIGNED_PHASE
                        event.phase = s.phase;
#endif
                        event.area = s.area;
                        event.material.indexPoint = grid.p + at*grid.indexDir;
#if GPIS_TABULATED
                        event.material.objectIndex = id;
                        event.material.localEll = p.value.z;
#else
                        event.material.mean = p.value.x;
                        event.material.meanGradient = float3(p.dx.x,p.dy.x,p.dz.x)/grid.voxelWidth;
#endif
                        return true;
                    }
                    opticalDepth += s.tau;
                }
                t = end;
            }
            if (t >= lengthInBox) break;
            [unroll] for (int k = 0; k < 3; ++k)
                if (edges[k] <= t) grid.cell[k] += grid.step[k];
        }
    }
    return false;
}

#endif

float groundDistance(float3 origin, float3 direction)
{
#if GPIS_TABULATED
    float height = gField.groundY;
#else
    const float height = 0.f;
#endif
    if (CB.gGroundHalfExtent <= 0.f || origin.y <= height || direction.y >= 0.f) return -1.f;
    float t = (height-origin.y)/direction.y;
    return all(abs(origin.xz+t*direction.xz) <= CB.gGroundHalfExtent) ? t : -1.f;
}

float sunTransmission(float3 origin, uint state, float3 toLight)
{
    if (groundDistance(origin,toLight) > 0.f) return 0.f;
    float tau;
    Collision unused;
#ifdef MACRO_DELTA
    uint shadowSeed = latticeHash(state ^ 0xaba2f987u);
    traceDelta(origin,toLight,1.e30f,true,shadowSeed,tau,unused);
    return tau;
#else
    if (traceMedium(origin,toLight,1.e30f,18.f,true,tau,unused)) return 0.f;
    return exp(-tau);
#endif
}

float3 environment(float3 direction, bool fromGround)
{
#ifdef MACRO_ENV
    float lod = fromGround ? max(0.f,log2(float(gSceneEnvMap.getDimensions().x)/32.f)) : 0.f;
    return CB.gSunSkyScale * gSceneEnvMap.eval(direction,lod);
#else
    return CB.gSunSkyScale * lerp(float3(.09f,.08f,.07f),float3(.55f,.68f,.86f),saturate(.5f+.5f*direction.y));
#endif
}

[numthreads(8,8,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 pixel = tid.xy;
    if (any(pixel >= CB.gFrameDim)) return;
#ifdef GPIS_VISIBILITY_PAIR
    gVisibilityPair[pixel] = 0.f;
    gCosinePair[pixel] = 0.f;
#endif
#ifdef MACRO_FIRST_HIT
    gFirstHit[pixel] = 0.f;
#endif
    uint state;
    float3 direction = normalize(gpisCameraRay(pixel,CB.gFrameDim,CB.gSeed,CB.gCameraU,CB.gCameraV,CB.gCameraW,state));
    float3 origin = CB.gCameraPosition;
    float3 beta = 1.f, radiance = 0.f;
    bool fromGround = false;
    [loop] for (uint bounce = 0; bounce <= CB.gMaxBounces; ++bounce)
    {
        if (CB.gUseRussianRoulette != 0u && bounce >= CB.gRussianRouletteStartBounce)
        {
            float survival = clamp(luminance(beta),.05f,.95f);
            if (draw(state) >= survival) break;
            beta /= survival;
        }
        float planeT = CB.gSdfPrimaryAlbedo != 0u ? -1.f : groundDistance(origin,direction);
        float lightT = 1.e30f;
#ifdef GPIS_SHADERBALL_REFERENCE
        float3 incident = shaderballLight(origin,direction,lightT);
        if (CB.gSdfPrimaryAlbedo != 0u) lightT = 1.e30f;
        if (planeT >= lightT) planeT = -1.f;
#endif
        float limit = planeT > 0.f ? planeT : lightT;
        float tau;
        Collision hit;
#ifdef MACRO_DELTA
        bool volume = traceDelta(origin,direction,limit,false,state,tau,hit);
        if (isnan(tau))
        {
            gOutput[pixel] = float4(tau);
#ifdef MACRO_COVERAGE
            gCoverage[pixel] = tau;
#endif
            return;
        }
#else
        bool volume = traceMedium(origin,direction,limit,-log(draw(state)),false,tau,hit);
#endif
#ifdef MACRO_COVERAGE
        if (bounce == 0u) gCoverage[pixel] = volume ? 1.f : 0.f;
#endif
        if (!volume && planeT <= 0.f)
        {
            if (CB.gSdfPrimaryAlbedo != 0u)
            {
                gOutput[pixel] = float4(0.f, 0.f, 0.f, CB.gSdfPrimaryDistance != 0u ? -1.f : 0.f);
                return;
            }
#ifdef GPIS_SHADERBALL_REFERENCE
            radiance += beta*incident;
#else
            radiance += beta*environment(direction,fromGround);
#endif
            break;
        }
        origin += (volume ? hit.distance : planeT)*direction;
        fromGround = !volume;
#if GPIS_TABULATED
        if (fromGround) origin.y = gField.groundY;
#else
        if (fromGround) origin.y = 0.f;
#endif
        float3 v = -direction, l = CB.gSunDirection;
        float3 response, weight, nextDir;
#ifdef GPIS_VISIBILITY_PAIR
        float3 probeNormal = 0.f;
#endif
        bool scatter = bounce < CB.gMaxBounces && CB.gSdfDirectOnly == 0u;
        if (volume)
        {
            float2 rm = float2(.5f, 0.f);
#ifdef GPIS_WEAVE
            float3 materialNormal = sampleWeaveNormal(hit, v, state);
#elif defined(GPIS_JOINT)
            float3 materialNormal = sampleJointNormal(hit, v, state);
#endif
            float3 albedo = sdfHitAlbedo(hit.material,GPIS_TABULATED != 0,state,rm);
            // Override the surface only, preserving the same free flight and ground.
            if (CB.gSdfFixedAlbedo.x >= 0.f) albedo = CB.gSdfFixedAlbedo;
            if (CB.gPhase == 3u) rm = CB.gSdfFixedRM;
#ifdef MACRO_FIRST_HIT
            if (bounce == 0u) gFirstHit[pixel] = float4(albedo,1.f);
#endif
            if (CB.gSdfPrimaryAlbedo != 0u)
            {
                // Keep the exact visible normal sampled for coupled materials,
                // including when a fixed albedo overrides the material color.
                if (CB.gSdfPrimaryNormals != 0u)
                {
#if !defined(GPIS_WEAVE) && !defined(GPIS_JOINT)
                    float3 materialNormal = sampleVisibleNormal(hit, v, state);
#endif
                    float n2 = dot(materialNormal, materialNormal);
                    float3 n = n2 > 0.f ? materialNormal * rsqrt(n2) : v;
                    gOutput[pixel] = float4(dot(n, direction) > 0.f ? -n : n, hit.distance);
                    return;
                }
                gOutput[pixel] = float4(albedo, CB.gSdfPrimaryDistance != 0u ? hit.distance : 1.f);
                return;
            }
#ifdef GPIS_SHADERBALL_REFERENCE
            // Sample the unconditioned local visible normal. Use the same
            // ideal coloured mirror as the fixed-lattice reference material.
            if (scatter)
            {
                nextDir = normalize(reflect(direction,sampleVisibleNormal(hit,v,state)));
                weight = albedo;
            }
#else
            if (CB.gPhase == 0u)
            {
                // Reflection Jacobian cancels v.n in the visible distribution.
                // The analytic phase and the sampled normal use the same m,A.
                response = 0.f;
                if (dot(v+l,v+l) > 1.e-12f)
                {
                    float3 h = normalize(v+l);
#if GPIS_SIGNED_PHASE
                    float key = phaseKeyResponse(hit.m,h,hit.area,hit.phase);
#else
                    float key = statKeyResponse(hit.m,h,hit.area,0.f);
#endif
                    response = evalFresnelSchlick(albedo,float3(1.f),saturate(dot(v,h))) * key;
                }
                if (scatter)
                {
                    float3 n = sampleVisibleNormal(hit,v,state);
                    nextDir = normalize(reflect(direction,n));
                    weight = evalFresnelSchlick(albedo,float3(1.f),saturate(dot(n,v)));
                }
            }
            else if (CB.gPhase == 2u)
            {
                // The same visible normal is used for the direct light and continuation.
#if defined(GPIS_WEAVE) || defined(GPIS_JOINT)
                float3 n = materialNormal;
#else
                float3 n = sampleVisibleNormal(hit,v,state);
#endif
#ifdef GPIS_VISIBILITY_PAIR
                probeNormal = n;
#endif
                weight = albedo;
                response = weight * (saturate(dot(n,l))*.31830988618f);
                if (scatter)
                {
                    float3 tangent, bitangent;
                    branchlessONB(n,tangent,bitangent);
                    float2 uv;
                    uv.x = draw(state);
                    uv.y = draw(state);
                    float pdf;
                    float3 d = sample_cosine_hemisphere_concentric(uv,pdf);
                    nextDir = normalize(tangent*d.x + bitangent*d.y + n*d.z);
                }
            }
            else
            {
                // Integrate a finite-width material by sampling the conditional
                // visible normal once and sharing it between NEE and continuation.
                float3 n = sampleVisibleNormal(hit,v,state);
#ifdef GPIS_VISIBILITY_PAIR
                probeNormal = n;
#endif
                GPISOpaqueBSDF bsdf = makeGPISBSDF(albedo,rm,saturate(dot(n,v)),CB.gSdfFrostbiteDiffuse != 0u);
                float pdf;
                response = evalGPISBSDF(bsdf,n,v,l,pdf);
                if (scatter)
                {
                    state += 0x9e3779b9u;
                    scatter = sampleGPISBSDF(bsdf,n,v,latticeHash(state),nextDir,weight);
                }
            }
#endif
        }
        else
        {
#if GPIS_TABULATED
            weight = tabulatedGroundColor(origin,CB.gGroundAlbedo);
#else
            weight = CB.gGroundAlbedo;
#endif
            response = weight * (saturate(l.y)*.31830988618f);
            float2 u;
            u.x = draw(state);
            u.y = draw(state);
            float pdf;
            nextDir = sample_cosine_hemisphere_concentric(u,pdf).xzy;
        }
#ifndef GPIS_SHADERBALL_REFERENCE
        bool lit = any(response > 0.f) && any(CB.gSunIrradiance > 0.f);
        bool traceLight = lit;
#ifdef GPIS_VISIBILITY_PAIR
        float cosA = saturate(dot(probeNormal, l));
        traceLight = traceLight || (bounce == 0u && cosA > 0.f);
#endif
        float transmission = 0.f;
        if (traceLight) transmission = sunTransmission(origin,state,l);
        if (lit) radiance += beta * CB.gSunIrradiance * response * transmission;
#ifdef GPIS_VISIBILITY_PAIR
        if (bounce == 0u && volume)
        {
            // Two local optical-depth integrals, sharing the same collision and normal.
            float cosB = saturate(dot(probeNormal,CB.gProbeDirection));
            float a = cosA > 0.f ? transmission : 0.f;
            float b = 0.f;
            if (cosB > 0.f) b = sunTransmission(origin,state ^ 0x426e0aabu,CB.gProbeDirection);
            gVisibilityPair[pixel] = float4(1.f,a,b,a*b);
            gCosinePair[pixel] = float4(a*cosA,b*cosB,cosA,cosB);
        }
#endif
#endif
        if (!scatter) break;
        beta *= weight;
        direction = nextDir;
    }
    gOutput[pixel] = float4(radiance,1.f);
}
