#ifndef GPIS_LATTICE_MODE
#define GPIS_LATTICE_MODE 0
#endif
#ifndef GPIS_UNIFIED_FIELD
#define GPIS_UNIFIED_FIELD 0
#endif
#ifndef GPIS_VISUALIZE_CLIPMAP
#define GPIS_VISUALIZE_CLIPMAP 0
#endif
#ifndef GPIS_SDF_SKY
#define GPIS_SDF_SKY 0
#endif
#ifndef GPIS_SDF_SUN
#define GPIS_SDF_SUN 0
#endif
#ifndef GPIS_SUNRISE_SKY
#define GPIS_SUNRISE_SKY 0
#endif
#ifdef GPIS_SDF_SCENE_ENV
import Scene.Lights.EnvMap;
ParameterBlock<EnvMap> gSceneEnvMap;
#endif
#include "SdfField.slang"
#include "Intersection.slang"
import Utils.Color.ColorHelpers;
static const uint kGPISGroupWidth = 8;
#if GPIS_UNIFIED_FIELD
#include "UnifiedGPIS.slang"
#endif

#ifndef GPIS_TEXTURED_MESH
#define GPIS_TEXTURED_MESH 0
#endif
#ifndef GPIS_SECOND_FIELD
#define GPIS_SECOND_FIELD 0
#endif
#ifndef GPIS_DENSITY_CLIPMAP
#define GPIS_DENSITY_CLIPMAP 0
#endif
#if GPIS_SECOND_FIELD
#include "CloudGPIS.slang"
#if GPIS_DENSITY_CLIPMAP
#include "DensityGPIS.slang"
#endif
#endif
#if GPIS_TEXTURED_MESH || GPIS_SECOND_FIELD || GPIS_UNIFIED_FIELD || GPIS_BAKED_MATERIAL
import Utils.Math.MathHelpers;
#endif
#if GPIS_TEXTURED_MESH
#include "MeshSurfaceUV.slang"
#endif
#if GPIS_BAKED_MATERIAL
#include "GPISBSDF.slang"
#endif

#if GPIS_TEXTURED_MESH || GPIS_SECOND_FIELD || GPIS_UNIFIED_FIELD || GPIS_BAKED_MATERIAL
float3 sampleGPISDiffuse(float3 normal, uint key)
{
    uint2 bits = uint2(latticeHash(key), latticeHash(key ^ 0x27d4eb2fu));
    float2 u = (float2(bits >> 9) + 0.5f) / 8388608.f;
    float pdf;
    float3 local = sample_cosine_hemisphere_concentric(u, pdf);
    float3 tangent, bitangent;
    branchlessONB(normal, tangent, bitangent);
    return normalize(tangent * local.x + bitangent * local.y + normal * local.z);
}
#endif

RWTexture2D<float4> gOutput;
#ifdef GPIS_WRITE_NORMAL_DEPTH
RWTexture2D<float4> gNormalDepth;
#endif
#ifdef GPIS_WRITE_ALBEDO_ROUGHNESS
RWTexture2D<float4> gAlbedoRoughness;
#endif
#ifdef GPIS_WRITE_HIT_INFO
RWTexture2D<float4> gHitInfo;
#endif

struct PassParameters
{
    uint2 gFrameDim;
    uint gSeed;
    uint gKernelMode;
    float3 gCameraPosition;
    float3 gCameraU;
    float3 gCameraV;
    float3 gCameraW;
    float gCorrelationLength;
    float gAmplitude;
    float gCorrelationLengthEnd;
    float gAmplitudeEnd;
    float2 gHeightRange;
    float gLatticeSpacingInEll;
#if GPIS_LATTICE_MODE
    float2 gLatticeBaseEll;
#endif
    float gKernelRadiusInEll;
    uint gUseRussianRoulette;
    uint gRussianRouletteStartBounce;
    uint gSdfPrimaryAlbedo;
    uint gSdfPrimaryDistance;
#if GPIS_BAKED_MATERIAL
    uint gSdfCoupled;
    uint gSdfUseBSDF;
    float gSdfRoughness;
    float gSdfMetallic;
    uint gSdfPrimaryRM;
    uint gSdfDirectOnly;
#endif
#if GPIS_SDF_SUN
    float3 gSunDirection;
    float3 gSunIrradiance;
    float gSunSkyScale;
#endif
#ifdef GPIS_SDF_GROUND
    float3 gGroundAlbedo;
    float gGroundHalfExtent;
#endif
    int gStationaryRadius;
    float2 gStationaryInvVariance;
#if GPIS_UNIFIED_FIELD
    float gFieldBandSigma;
#endif
#if GPIS_NATIVE_GRID
    float gBakedLatticeSpacing;
#endif
    uint gPrimaryNormals;
#if GPIS_SECOND_FIELD
    uint gSurfaceEnabled, gCloudEnabled;
    float3 gCloudCenter, gCloudRadii;
    float gCloudAmplitude, gCloudMeanOffset;
#if GPIS_DENSITY_CLIPMAP
    float3 gDensityTranslation;
    float gDensityWorldScale, gDensityExtinctionScale;
#endif
#endif
#if GPIS_SECOND_FIELD || GPIS_UNIFIED_FIELD
    float gCloudCorrelationLength;
    float3 gCloudColor;
#endif
};
uniform PassParameters CB;

// These observations belong to the camera flight of the actual lighting sample.
// An explicit ground hit has valid geometry but contributes no GPIS coverage.
void writePrimaryGuides(uint2 pixel, float3 normal, float distance, float3 albedo, float2 rm, bool groundHit, float cloudWeight)
{
#ifdef GPIS_WRITE_NORMAL_DEPTH
    gNormalDepth[pixel] = float4(normal, distance);
#endif
#ifdef GPIS_WRITE_ALBEDO_ROUGHNESS
    gAlbedoRoughness[pixel] = float4(albedo, rm.x);
#endif
#ifdef GPIS_WRITE_HIT_INFO
    bool debugView = GPIS_VISUALIZE_CLIPMAP != 0 || CB.gPrimaryNormals != 0u || CB.gSdfPrimaryAlbedo != 0u;
    bool fieldHit = distance >= 0.f && !groundHit;
    gHitInfo[pixel] = float4(fieldHit ? 1.f : 0.f, fieldHit ? cloudWeight : 0.f, rm.y, debugView ? 1.f : 0.f);
#endif
}

void writeEmptyGuides(uint2 pixel)
{
    writePrimaryGuides(pixel, float3(0.f), -1.f, float3(0.f), float2(0.f), false, 0.f);
}

bool clipBox(float3 origin, float3 direction, float3 lower, float3 upper, inout float2 span)
{
    [unroll]
    for (int axis = 0; axis < 3; ++axis)
    {
        if (direction[axis] == 0)
        {
            if (origin[axis] < lower[axis] || origin[axis] > upper[axis]) return false;
            continue;
        }
        float2 t = (float2(lower[axis], upper[axis]) - origin[axis]) / direction[axis];
        span = float2(max(span.x, min(t.x, t.y)), min(span.y, max(t.x, t.y)));
    }
    return span.x < span.y;
}

#if GPIS_SUNRISE_SKY
#include "SunriseLighting.slang"
#endif

float3 incidentLight(float3 origin, float3 direction, out float lightDistance)
{
#if GPIS_MESH_CLIPMAP && (!GPIS_SDF_LOD || GPIS_SDF_SKY || GPIS_SDF_SUN)
    lightDistance = 1.e30f;
    float sky = saturate(0.5f + 0.5f * direction.y);
    float3 environment = lerp(float3(0.09f, 0.08f, 0.07f), float3(0.55f, 0.68f, 0.86f), sky);
#if GPIS_SDF_SUN
    // The delta light is sampled explicitly at each shaded hit.
#if GPIS_SUNRISE_SKY
    return sunriseIndirect(direction, sky);
#elif defined(GPIS_SDF_SCENE_ENV)
    return CB.gSunSkyScale * gSceneEnvMap.eval(direction);
#else
    return CB.gSunSkyScale * environment;
#endif
#else
    float key = pow(saturate(dot(direction, normalize(float3(-0.55f, 0.8f, 0.3f)))), 16.f);
    return environment + key * float3(3.f, 2.8f, 2.5f);
#endif
#else
    // The reference shaderball uses a one-sided 5 x 5 quad rotated 160 degrees about X.
    static const float invPi = 0.31830988618f;
    static const float3 lightCenter = float3(0.f, 5.f, 2.01f);
    static const float3 lightNormal = float3(0.f, -0.93969262f, 0.34202014f);
    static const float3 lightZAxis = float3(0.f, -0.34202014f, -0.93969262f);
    float facing = dot(direction, lightNormal);
    if (facing != 0.f)
    {
        float t = dot(lightCenter - origin, lightNormal) / facing;
        float3 offset = origin + t * direction - lightCenter;
        if (t > 0.f && abs(offset.x) <= 2.5f && abs(dot(offset, lightZAxis)) <= 2.5f)
        {
            lightDistance = t;
            return facing < 0.f ? float3(300.f, 300.f, 200.f) * (invPi / 25.f) : float3(0.f);
        }
    }
    lightDistance = 1.e30f;
    return float3(2.5f, 2.5f, 1.5f) * (0.25f * invPi);
#endif
}

#ifdef GPIS_SDF_GROUND
float groundDistance(float3 origin, float3 direction)
{
#if GPIS_TABULATED
    float height = gField.groundY;
#else
    float height = 0.f;
#endif
    if (origin.y <= height || direction.y >= 0.f) return -1.f;
    float t = (height - origin.y) / direction.y;
    return all(abs(origin.xz + t * direction.xz) <= CB.gGroundHalfExtent) ? t : -1.f;
}
#endif

#if GPIS_SDF_SUN
bool sunVisible(float3 hit, float3 gradient, uint flightSeed, uint groupIndex, float spacing, bool conditioned)
{
#ifdef GPIS_SDF_GROUND
    if (groundDistance(hit, CB.gSunDirection) > 0.f) return false;
#endif
    float2 span = float2(0.f, 1.e30f);
    if (!clipBox(hit, CB.gSunDirection, gField.boundsMin, gField.boundsMax, span)) return true;
    // Condition a new 1D flight at the exact root using its unnormalized
    // gradient. An origin offset would invalidate the birth constraint.
    float distance, cloudWeight;
    float3 ignoredGradient;
#if GPIS_BAKED_MATERIAL
    SdfMaterialHit ignoredMaterial;
#endif
    return !unifiedGPISIntersect(hit, CB.gSunDirection, span.x, span.y, latticeHash(flightSeed ^ 0x94d049bbu),
                                spacing, CB.gKernelRadiusInEll, CB.gFieldBandSigma, conditioned, gradient, groupIndex,
                                distance, ignoredGradient, cloudWeight
#if GPIS_BAKED_MATERIAL
                                , ignoredMaterial
#endif
                                );
}
#endif

#if GPIS_UNIFIED_FIELD && GPIS_VISUALIZE_CLIPMAP
#include "ClipmapVoxelView.slang"
#else
[numthreads(kGPISGroupWidth, kGPISGroupWidth, 1)]
void main(uint3 threadID : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    uint2 pixel = threadID.xy;
    if (any(pixel >= CB.gFrameDim)) return;
    uint seed;
    float3 cameraRay = gpisCameraRay(pixel, CB.gFrameDim, CB.gSeed, CB.gCameraU, CB.gCameraV, CB.gCameraW, seed);
    float3 origin = CB.gCameraPosition;
    float3 direction = normalize(cameraRay);
#if GPIS_TEXTURED_MESH
    float pixelAngle = 2.f * max(length(CB.gCameraU) / CB.gFrameDim.x, length(CB.gCameraV) / CB.gFrameDim.y) / length(cameraRay);
    float pathLength = 0.f;
#endif

#if GPIS_UNIFIED_FIELD
#if GPIS_TABULATED
    float spacing = CB.gLatticeSpacingInEll; // Scaled by each object's minimum ell or by each stationary level.
#elif GPIS_NATIVE_GRID
    float spacing = CB.gBakedLatticeSpacing;
#else
    float spacing = CB.gLatticeSpacingInEll * min(CB.gCorrelationLength, CB.gCloudCorrelationLength);
#endif
#else
    LatticeKernel kernel;
    kernel.nonstationary = CB.gKernelMode;
    kernel.lengthScale = float2(CB.gCorrelationLength, CB.gCorrelationLengthEnd);
    kernel.amplitude = float2(CB.gAmplitude, CB.gAmplitudeEnd);
    kernel.heightRange = CB.gHeightRange;
    kernel.latticeSpacingInEll = CB.gLatticeSpacingInEll;
    kernel.kernelRadiusInEll = CB.gKernelRadiusInEll;
    kernel.stationaryRadius = CB.gStationaryRadius;
    kernel.stationaryInvVariance = CB.gStationaryInvVariance;
#endif

    float3 throughput = float3(1.f);
    float3 radiance = float3(0.f);
    float3 gradient = float3(0.f);
#ifdef GPIS_SDF_GROUND
    bool previousGround = false;
#endif
#if GPIS_SECOND_FIELD
    bool previousWasCloud = false;
#endif
    [loop]
    for (uint bounce = 0; bounce <= 20; ++bounce)
    {
        uint flightSeed = latticeHash(seed + (bounce + 1u) * 0x9e3779b9u);
        // At the start of this flight all scattering branches have already applied
        // the albedo for exactly 'bounce' hits. Use a separate draw before tracing.
        if (CB.gUseRussianRoulette != 0u && bounce >= CB.gRussianRouletteStartBounce)
        {
            float weight = luminance(throughput);
            if (weight <= 0.f) break;
            float survival = clamp(weight, 0.05f, 0.95f);
            float u = (float(latticeHash(flightSeed ^ 0xa511e9b3u) >> 9) + 0.5f) / 8388608.f;
            if (u >= survival) break;
            throughput /= survival;
        }
        float lightDistance;
        float3 light = incidentLight(origin, direction, lightDistance);
#if GPIS_TABULATED && defined(GPIS_SDF_SCENE_ENV) && defined(GPIS_SDF_GROUND)
        // Filter only the diffuse ground's incoming environment. Small hot
        // luminaires otherwise dominate the noise when sampled by cosine alone.
        if (previousGround)
        {
            float lod = max(0.f, log2(float(gSceneEnvMap.getDimensions().x) / 32.f));
            light = CB.gSunSkyScale * gSceneEnvMap.eval(direction, lod);
        }
#endif
        if (CB.gSdfPrimaryAlbedo != 0u) lightDistance = 1.e30f;
        float2 span = float2(0.f, lightDistance);
        bool hit = false;
        float distance = 0.f;
        float3 birthGradient = gradient;
        bool traceSurface = true;
        bool conditionSurface = bounce != 0;
        bool groundHit = false;
#ifdef GPIS_SDF_GROUND
        // The plane is independent of the GP, including inside its bounding box.
        // Keep the original hit mask for primary albedo and distance diagnostics.
        conditionSurface = conditionSurface && !previousGround;
        float planeT = CB.gSdfPrimaryAlbedo == 0u ? groundDistance(origin, direction) : -1.f;
        if (planeT > 0.f) span.y = min(span.y, planeT);
#endif
        float cloudWeight = 0.f;
#if GPIS_BAKED_MATERIAL
        SdfMaterialHit materialHit = {};
#endif
#if GPIS_SECOND_FIELD
        traceSurface = CB.gSurfaceEnabled != 0u;
        conditionSurface = conditionSurface && !previousWasCloud;
#endif
        if (traceSurface && clipBox(origin, direction, gField.boundsMin, gField.boundsMax, span))
        {
#if GPIS_UNIFIED_FIELD
            hit = unifiedGPISIntersect(origin, direction, span.x, span.y, flightSeed, spacing, CB.gKernelRadiusInEll,
                                       CB.gFieldBandSigma, conditionSurface, birthGradient, groupIndex, distance, gradient, cloudWeight
#if GPIS_BAKED_MATERIAL
                                       , materialHit
#endif
                                       );
#else
            hit = latticeIntersect(origin, direction, span.x, span.y, flightSeed, kernel, conditionSurface,
                                   birthGradient, distance, gradient
#if GPIS_BAKED_MATERIAL
                                   , materialHit
#endif
                                   );
#endif
        }
#if GPIS_SECOND_FIELD
        // The two GPIS flights have independent random coefficients. Only the
        // field that produced the previous hit inherits its value and gradient.
        bool cloudHit = false;
        if (CB.gCloudEnabled != 0u)
        {
            float cloudDistance;
            float3 cloudGradient;
            float limit = hit ? distance : lightDistance;
            uint cloudSeed = latticeHash(flightSeed ^ 0x650ea347u);
#if GPIS_DENSITY_CLIPMAP
            cloudHit = densityGPISIntersect(origin, direction, limit, CB.gDensityTranslation, CB.gDensityWorldScale,
                                            CB.gCloudCorrelationLength, CB.gCloudAmplitude, CB.gDensityExtinctionScale,
                                            cloudSeed, previousWasCloud, birthGradient, cloudDistance, cloudGradient);
#else
            cloudHit = cloudGPISIntersect(origin, direction, limit, CB.gCloudCenter, CB.gCloudRadii,
                                          CB.gCloudCorrelationLength, CB.gCloudAmplitude, CB.gCloudMeanOffset,
                                          cloudSeed, previousWasCloud, birthGradient, cloudDistance, cloudGradient);
#endif
            if (cloudHit && cloudDistance < limit)
            {
                hit = true;
                distance = cloudDistance;
                gradient = cloudGradient;
            }
            else cloudHit = false;
        }
        previousWasCloud = cloudHit;
        cloudWeight = cloudHit ? 1.f : 0.f;
#elif GPIS_NATIVE_GRID
        // Fixed assets are standalone. Only spatial clipmaps carry a mixture weight.
        cloudWeight = GPIS_BAKED_CLOUD != 0 ? 1.f : 0.f;
#endif
        if (CB.gPrimaryNormals != 0u)
        {
            writeEmptyGuides(pixel);
            float n2 = dot(gradient, gradient);
            float3 n = n2 > 0.f ? gradient * rsqrt(n2) : -direction;
            // Nonnegative world arclength denotes a hit; -1 keeps zero-distance hits distinct from misses.
            gOutput[pixel] = hit ? float4(dot(n, direction) > 0.f ? -n : n, distance) : float4(0.f, 0.f, 0.f, -1.f);
            return;
        }
#ifdef GPIS_SDF_GROUND
        groundHit = !hit && planeT > 0.f && planeT < lightDistance;
        previousGround = groundHit;
        if (groundHit)
        {
            hit = true;
            distance = planeT;
            gradient = float3(0.f, 1.f, 0.f);
        }
#endif
        if (!hit)
        {
            if (bounce == 0) writeEmptyGuides(pixel);
            if (CB.gSdfPrimaryAlbedo != 0u) { gOutput[pixel] = float4(0.f, 0.f, 0.f, CB.gSdfPrimaryDistance != 0u ? -1.f : 0.f); return; }
#if GPIS_SUNRISE_SKY
            if (bounce == 0) light = sunriseBackground(direction);
#endif
            radiance += throughput * light;
            break;
        }
#if GPIS_SUNRISE_SKY
        if (bounce == 0 && CB.gSdfPrimaryAlbedo == 0u)
        {
            sunriseHaze(direction, distance, length(gField.boundsMax - gField.boundsMin), radiance, throughput);
        }
#endif
        origin += distance * direction;
#ifdef GPIS_SDF_GROUND
#if GPIS_TABULATED
        if (groundHit) origin.y = gField.groundY;
#else
        if (groundHit) origin.y = 0.f;
#endif
#endif
        float n2 = dot(gradient, gradient);
        if (!(n2 > 0.f) && CB.gSdfPrimaryAlbedo == 0u)
        {
            if (bounce == 0) writePrimaryGuides(pixel, -direction, distance, float3(0.f), float2(1.f, 0.f), groundHit, cloudWeight);
            break;
        }
        float3 normal = n2 > 0.f ? gradient * rsqrt(n2) : -direction;
        if (dot(normal, direction) > 0.f) normal = -normal;
#if GPIS_TEXTURED_MESH
        pathLength += distance;
#endif
        float hitAlpha = CB.gSdfPrimaryDistance != 0u ? distance : 1.f;
#if GPIS_SECOND_FIELD || (GPIS_UNIFIED_FIELD && !GPIS_TEXTURED_MESH && !GPIS_NATIVE_GRID)
#if GPIS_UNIFIED_FIELD && !GPIS_SDF_LOD
        // Sample the diffuse/cloud and mirror/surface lobes in proportion to their weights.
        float chooseLobe = (float(latticeHash(flightSeed ^ 0x47a94e1bu) >> 9) + 0.5f) / 8388608.f;
        if (chooseLobe < cloudWeight)
#else
        if (cloudHit)
#endif
        {
            if (bounce == 0) writePrimaryGuides(pixel, normal, distance, CB.gCloudColor, float2(1.f, 0.f), groundHit, cloudWeight);
            if (CB.gSdfPrimaryAlbedo != 0u) { gOutput[pixel] = float4(CB.gCloudColor, hitAlpha); return; }
            throughput *= CB.gCloudColor;
            direction = sampleGPISDiffuse(normal, seed ^ ((bounce + 1u) * 0xc2b2ae35u));
            continue;
        }
#endif
#if GPIS_TEXTURED_MESH || GPIS_BAKED_MATERIAL || GPIS_BAKED_CLOUD
#if GPIS_BAKED_CLOUD
        float3 albedo = CB.gCloudColor;
#elif GPIS_BAKED_MATERIAL
        float2 rm = float2(CB.gSdfRoughness, CB.gSdfMetallic);
#ifdef GPIS_SDF_GROUND
        float3 albedo = CB.gGroundAlbedo;
#if GPIS_TABULATED
        if (groundHit && gField.objectCount == 2u)
        {
            bool chess = gField.objectCells[0].w == 0;
            float2 uv = chess ? origin.xz / .1725f : origin.xz / float2(.502f, .2f);
            int2 tile = int2(floor(uv));
            float light = float((tile.x + tile.y) & 1);
            if (chess && all(abs(origin.xz) < .80375f))
                albedo = any(abs(uv) > 4.f) ? float3(.14f, .062f, .027f)
                                            : lerp(float3(.08f, .04f, .02f), float3(.78f, .65f, .51f), light);
            else if (!chess) albedo = lerp(.2f, .8f, light);
        }
#endif
        if (!groundHit) albedo = sdfHitAlbedo(materialHit, CB.gSdfCoupled != 0u, flightSeed, rm);
        else rm = float2(1.f, 0.f);
#else
        float3 albedo = sdfHitAlbedo(materialHit, CB.gSdfCoupled != 0u, flightSeed, rm);
#endif
#elif GPIS_UNIFIED_FIELD && !GPIS_BAKED_MOUNTAIN
        float3 albedo = CB.gCloudColor;
        if (cloudWeight < 1.f)
            albedo = lerp(sampleMeshAlbedo(meshSurfaceUV(origin), direction, normal, pathLength * pixelAngle), CB.gCloudColor, cloudWeight);
#else
        float3 albedo = sampleMeshAlbedo(meshSurfaceUV(origin), direction, normal, pathLength * pixelAngle);
#endif
#if GPIS_BAKED_MATERIAL && !GPIS_BAKED_CLOUD
        if (bounce == 0) writePrimaryGuides(pixel, normal, distance, albedo, rm, groundHit, cloudWeight);
        if (CB.gSdfPrimaryRM != 0u) { gOutput[pixel] = float4(rm, 0.f, hitAlpha); return; }
#else
        if (bounce == 0) writePrimaryGuides(pixel, normal, distance, albedo, float2(1.f, 0.f), groundHit, cloudWeight);
#endif
        if (CB.gSdfPrimaryAlbedo != 0u) { gOutput[pixel] = float4(albedo, hitAlpha); return; }
#if GPIS_BAKED_MATERIAL && !GPIS_BAKED_CLOUD
        // Reuse one material draw for direct light and the continuation ray.
        bool useBSDF = CB.gSdfUseBSDF != 0u && !groundHit;
        GPISOpaqueBSDF bsdf = {};
        if (useBSDF) bsdf = makeGPISBSDF(albedo, rm, dot(normal, -direction));
        else throughput *= albedo;
#else
        // Cosine sampling cancels Lambert's cosine / pi term in the path weight.
        throughput *= albedo;
#endif
#if GPIS_SDF_SUN
        float cosLight = saturate(dot(normal, CB.gSunDirection));
        if (cosLight > 0.f && any(CB.gSunIrradiance > 0.f))
        {
            if (sunVisible(origin, gradient, flightSeed, groupIndex, spacing, !groundHit))
            {
                float3 response = float3(cosLight * 0.31830988618f);
#if GPIS_BAKED_MATERIAL && !GPIS_BAKED_CLOUD
                float ignoredPdf;
                if (useBSDF) response = evalGPISBSDF(bsdf, normal, -direction, CB.gSunDirection, ignoredPdf);
#endif
                radiance += throughput * CB.gSunIrradiance * response;
            }
        }
#endif
#if GPIS_BAKED_MATERIAL && !GPIS_BAKED_CLOUD
        if (CB.gSdfDirectOnly != 0u) break;
        if (useBSDF)
        {
            float3 nextDirection, weight;
            if (!sampleGPISBSDF(bsdf, normal, -direction, flightSeed, nextDirection, weight)) break;
            throughput *= weight;
            direction = nextDirection;
            continue;
        }
#endif
        direction = sampleGPISDiffuse(normal, seed ^ ((bounce + 1u) * 0x165667b1u));
#else
        if (bounce == 0) writePrimaryGuides(pixel, normal, distance, float3(0.15f, 0.8f, 0.5f), float2(0.f, 1.f), groundHit, cloudWeight);
        if (CB.gSdfPrimaryAlbedo != 0u) { gOutput[pixel] = float4(0.15f, 0.8f, 0.5f, hitAlpha); return; }
        direction = normalize(reflect(direction, normal));
        throughput *= float3(0.15f, 0.8f, 0.5f);
#endif
    }
    gOutput[pixel] = float4(radiance, 1.f);
}
#endif
