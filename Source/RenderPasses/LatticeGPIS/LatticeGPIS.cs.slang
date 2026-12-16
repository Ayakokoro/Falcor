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
#ifdef GPIS_VISIBILITY_PAIR
RWTexture2D<float4> gVisibilityPair, gCosinePair;
#endif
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
    float3 gSdfFixedAlbedo;
    uint gSdfFrostbiteDiffuse;
    uint gSdfUseBSDF;
    float gSdfRoughness;
    float gSdfMetallic;
    uint gSdfPrimaryRM;
    uint gSdfDirectOnly;
#endif
#if GPIS_SDF_SUN
    float3 gSunDirection;
#ifdef GPIS_VISIBILITY_PAIR
    float3 gProbeDirection;
#endif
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



#if GPIS_SUNRISE_SKY
#include "SunriseLighting.slang"
#endif

#include "ShaderballLighting.slang"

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
    return shaderballLight(origin, direction, lightDistance);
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

#ifdef GPIS_STATISTICAL_GUIDES
#include "StatisticalGuides.slang"
#endif

#if GPIS_SDF_SUN
bool sunVisible(float3 hit, float3 gradient, uint flightSeed, UnifiedPath path, float spacing, bool conditioned, float3 toLight)
{
#ifdef GPIS_SDF_GROUND
    if (groundDistance(hit, toLight) > 0.f) return false;
#endif
    float2 span = float2(0.f, 1.e30f);
    if (!clipBox(hit, toLight, gField.boundsMin, gField.boundsMax, span)) return true;
    // Condition a new 1D flight at the exact root using its unnormalized
    // gradient. An origin offset would invalidate the birth constraint.
    float distance, cloudWeight;
    float3 ignoredGradient;
#if GPIS_BAKED_MATERIAL
    SdfMaterialHit ignoredMaterial;
#endif
#ifdef GPIS_SHADOW_ANY_HIT
    path.anyHit = true;
#endif
    // Sample a fresh segment given only the hit and its unnormalized gradient.
    return !unifiedGPISIntersect(hit, toLight, span.x, span.y, latticeHash(flightSeed ^ 0x94d049bbu),
                                spacing, CB.gKernelRadiusInEll, CB.gFieldBandSigma, conditioned, gradient, path,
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
void tracePixel(uint2 pixel, uint groupIndex)
{
#ifdef GPIS_VISIBILITY_PAIR
    gVisibilityPair[pixel] = 0.f;
    gCosinePair[pixel] = 0.f;
#endif
    uint seed;
    float3 cameraRay = gpisCameraRay(pixel, CB.gFrameDim, CB.gSeed, CB.gCameraU, CB.gCameraV, CB.gCameraW, seed);
    float3 origin = CB.gCameraPosition;
    float3 direction = normalize(cameraRay);
#if GPIS_TEXTURED_MESH
    float pixelAngle = 2.f * max(length(CB.gCameraU) / CB.gFrameDim.x, length(CB.gCameraV) / CB.gFrameDim.y) / length(cameraRay);
    float pathLength = 0.f;
#endif

#if GPIS_UNIFIED_FIELD
    UnifiedPath path = {};
    path.groupIndex = groupIndex;
#if GPIS_MIXTURE
    // One independent Bernoulli draw per camera sample. Keep all existing
    // random streams intact, including the deterministic weight 0 and 1 cases.
    float uComponent = (float(latticeHash(seed ^ 0x47b61a2eu) >> 9) + 0.5f) / 8388608.f;
    path.secondComponent = uComponent >= gField.mixtureWeight;
#endif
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
                                       CB.gFieldBandSigma, conditionSurface, birthGradient, path, distance, gradient, cloudWeight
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
        // Fixed assets are standalone. Only spatial clipmaps carry a cloud weight.
        cloudWeight = GPIS_BAKED_CLOUD != 0 ? 1.f : 0.f;
#endif
        // Keep the GP derivative for conditioning subsequent flights, including
        // sun rays. Only the BSDF and the reported shading guides see this normal.
        float3 shadingGradient = gradient;
#if GPIS_TRANSVERSE_MODE == 7
        if (hit) shadingGradient = canopyShadingNormal(materialHit.indexPoint, direction, flightSeed, gradient);
#endif
        if (CB.gPrimaryNormals != 0u)
        {
            writeEmptyGuides(pixel);
            float n2 = dot(shadingGradient, shadingGradient);
            float3 n = n2 > 0.f ? shadingGradient * rsqrt(n2) : -direction;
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
            shadingGradient = gradient;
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
        float n2 = dot(shadingGradient, shadingGradient);
        if (!(n2 > 0.f) && CB.gSdfPrimaryAlbedo == 0u)
        {
            if (bounce == 0) writePrimaryGuides(pixel, -direction, distance, float3(0.f), float2(1.f, 0.f), groundHit, cloudWeight);
            break;
        }
        float3 normal = n2 > 0.f ? shadingGradient * rsqrt(n2) : -direction;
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
        if (groundHit) albedo = tabulatedGroundColor(origin, albedo);
#endif
        if (!groundHit) albedo = sdfHitAlbedo(materialHit, CB.gSdfCoupled != 0u, flightSeed, rm);
        else rm = float2(1.f, 0.f);
#else
        float3 albedo = sdfHitAlbedo(materialHit, CB.gSdfCoupled != 0u, flightSeed, rm);
#endif
        if (!groundHit && CB.gSdfFixedAlbedo.x >= 0.f) albedo = CB.gSdfFixedAlbedo;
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
#ifdef GPIS_SHADERBALL_REFERENCE
        throughput *= albedo;
        if (groundHit) direction = sampleGPISDiffuse(normal, seed ^ ((bounce + 1u) * 0x165667b1u));
        else direction = normalize(reflect(direction, normal));
#else
#if GPIS_BAKED_MATERIAL && !GPIS_BAKED_CLOUD
        // Reuse one material draw for direct light and the continuation ray.
        bool useBSDF = CB.gSdfUseBSDF != 0u && !groundHit;
        GPISOpaqueBSDF bsdf = {};
        if (useBSDF) bsdf = makeGPISBSDF(albedo, rm, dot(normal, -direction), CB.gSdfFrostbiteDiffuse != 0u);
        else throughput *= albedo;
#else
        // Cosine sampling cancels Lambert's cosine / pi term in the path weight.
        throughput *= albedo;
#endif
#if GPIS_SDF_SUN
        float cosLight = saturate(dot(normal, CB.gSunDirection));
        bool traceLight = any(CB.gSunIrradiance > 0.f);
#ifdef GPIS_VISIBILITY_PAIR
        traceLight = traceLight || bounce == 0;
        float visibleA = 0.f;
#endif
        if (cosLight > 0.f && traceLight)
        {
            if (sunVisible(origin, gradient, flightSeed, path, spacing, !groundHit, CB.gSunDirection))
            {
#ifdef GPIS_VISIBILITY_PAIR
                visibleA = 1.f;
#endif
                float3 response = float3(cosLight * 0.31830988618f);
#if GPIS_BAKED_MATERIAL && !GPIS_BAKED_CLOUD
                float ignoredPdf;
                if (useBSDF) response = evalGPISBSDF(bsdf, normal, -direction, CB.gSunDirection, ignoredPdf);
#endif
                radiance += throughput * CB.gSunIrradiance * response;
            }
        }
#ifdef GPIS_VISIBILITY_PAIR
        if (bounce == 0 && !groundHit)
        {
            // Independent 1D flights conditional on the same root and its full gradient.
            // Probe B never changes the light transport or the continuation stream.
            float cosB = saturate(dot(normal, CB.gProbeDirection));
            float visibleB = 0.f;
            if (cosB > 0.f && sunVisible(origin, gradient, flightSeed ^ 0x426e0aabu, path, spacing, true, CB.gProbeDirection))
                visibleB = 1.f;
            gVisibilityPair[pixel] = float4(1.f, visibleA, visibleB, visibleA * visibleB);
            gCosinePair[pixel] = float4(visibleA * cosLight, visibleB * cosB, cosLight, cosB);
        }
#endif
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
#endif
#else
        if (bounce == 0) writePrimaryGuides(pixel, normal, distance, float3(0.15f, 0.8f, 0.5f), float2(0.f, 1.f), groundHit, cloudWeight);
        if (CB.gSdfPrimaryAlbedo != 0u) { gOutput[pixel] = float4(0.15f, 0.8f, 0.5f, hitAlpha); return; }
        direction = normalize(reflect(direction, normal));
        throughput *= float3(0.15f, 0.8f, 0.5f);
#endif
    }
    gOutput[pixel] = float4(radiance, 1.f);
}

[numthreads(kGPISGroupWidth, kGPISGroupWidth, 1)]
void main(uint3 threadID : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex)
{
    uint2 pixel = threadID.xy;
    if (any(pixel >= CB.gFrameDim)) return;
#ifdef GPIS_TRAVERSAL_STATS
    traversalWork = 0u;
#endif
#ifdef GPIS_NODE_STATS
    nodeWork = 0u;
#endif
    tracePixel(pixel, groupIndex);
#ifdef GPIS_NODE_STATS
    gNodeStats[pixel] = nodeWork;
#endif
#ifdef GPIS_TRAVERSAL_STATS
    gTraversalStats[pixel] = traversalWork;
#endif
}
#endif
