#include "RayMarchingMaterial.slang"
#include "Math/Triangle.slang"
import Scene.SceneTypes;
import Scene.Scene;
import Scene.Lights.EnvMap;
import Rendering.Lights.EnvMapSampler;
import Rendering.Lights.LightHelpers;
import Rendering.Lights.EmissiveLightSamplerHelpers;
import Rendering.Lights.EmissiveLightSamplerInterface;
import Utils.Sampling.SampleGeneratorInterface;

#define LIGHT_TYPES 3

#ifndef USE_ANALYTIC_LIGHTS
#define USE_ANALYTIC_LIGHTS 0
#endif

const static float MinLightDistance = 1e-6;

ParameterBlock<EnvMapSampler> gEnvMapSampler;

struct LightSample
{
    bool fromEnvironment;
    float3 l;
    float3 h;
    float distance;
    float3 lightColor; // Analytic samples include the light's sampling and selection weights.
    float pdf;
};

bool checkHitEmissive(float3 posW, float tolerance, out float3 lightColor)
{
    float minDistance = tolerance;
    uint n = gScene.lightCollection.getActiveTriangleCount();
    uint selectedID;
    float2 selecetdUV;
    for (uint i = 0; i < n; i++)
    {
        const EmissiveTriangle tri = gScene.lightCollection.getTriangle(i);
        float3 bary;
        float3 closest = closestPointOnTriangle(posW, tri.posW[0], tri.posW[1], tri.posW[2], bary);
        float distance = length(posW - closest);
        if (distance < minDistance)
        {
            minDistance = distance;
            selectedID = tri.materialID;
            selecetdUV = tri.getTexCoord(bary);
        }
    }

    if (minDistance < tolerance)
    {
        lightColor = gScene.materials.evalEmissive(selectedID, selecetdUV);
        return true;
    }
    lightColor = 0;
    return false;
}

bool inline sampleGeneralLight<S : ISampleGenerator>(float3 posW, float3 v, inout S sg, inout LightSample ls)
{
    // Sample each active light, then resample one candidate for the shadow ray.
    // This keeps a large, distant key light competitive with many local lights.
    float totalWeight = 0.f;
    float selectedWeight = 0.f;
    for (uint i = 0; i < gScene.getLightCount(); ++i)
    {
        LightData light = gScene.getLight(i);
        AnalyticLightSample candidate;
        if (!sampleLight(posW, light, sg, candidate)) continue;
        float weight = candidate.Li.r + candidate.Li.g + candidate.Li.b;
        if (weight <= 0.f) continue;
        totalWeight += weight;
        if (selectedWeight == 0.f || sampleNext1D(sg) * totalWeight < weight)
        {
            selectedWeight = weight;
            ls.lightColor = candidate.Li;
            ls.l = candidate.dir;
            ls.distance = (light.type == LightType::Directional || light.type == LightType::Distant)
                ? -1.f : candidate.distance;
        }
    }
    if (selectedWeight == 0.f) return false;
    // Li already includes the area-to-solid-angle Jacobian. Only undo the
    // discrete selection here, leaving the outer light-type PDF to the caller.
    ls.lightColor *= totalWeight / selectedWeight;
    ls.h = normalizeSafe(ls.l + v);
    ls.pdf = 1.f;
    return true;
}

bool inline sampleEmmisive<S : ISampleGenerator>(float3 posW, float3 v, inout S sg, inout LightSample ls)
{
    TriangleLightSample tls;
    uint triangleCount = gScene.lightCollection.getActiveTriangleCount();

    if (triangleCount == 0)
        return false;

    float uLight = Next(sg);
    uint idx = min((uint)(uLight * triangleCount), triangleCount - 1);
    uint triangleIndex = gScene.lightCollection.activeTriangles[idx];
    float triangleSelectionPdf = 1.f / (float)triangleCount;

    // Sample the triangle uniformly.
    float2 u = sampleNext2D(sg);
    if (!sampleTriangle(posW, triangleIndex, u, tls))
        return false;

    ls.l = tls.dir;
    ls.h = normalizeSafe(ls.l + v);
    ls.distance = max(tls.distance, MinLightDistance);
    ls.lightColor = tls.Le;
    ls.pdf = tls.pdf * triangleSelectionPdf;
    return true;
}

bool inline sampleEnvMap<S : ISampleGenerator>(float3 posW, float3 v, RayMarchingSurface BRDF, inout S sg, inout LightSample ls)
{
    float bsdfWeight = BRDF.calcBRDFWeight(v);
    ls.pdf = 0;

    if (Next(sg) <= bsdfWeight)
    {
        BRDF.sample(v, ls.l, ls.h, sg);
    }
    else
    {
        EnvMapSample envSample;
        gEnvMapSampler.sample(Next2(sg), envSample);
        ls.l = envSample.dir;
        ls.h = normalizeSafe(ls.l + v);
    }
    if (bsdfWeight > 0)
        ls.pdf += bsdfWeight * BRDF.evalPdf(ls.l, v, ls.h);
    if (bsdfWeight < 1)
        ls.pdf += (1 - bsdfWeight) * gEnvMapSampler.evalPdf(ls.l);

    ls.lightColor = gEnvMapSampler.eval(ls.l);
    ls.fromEnvironment = true;
    ls.distance = -1;
    return true;
}

inline bool sampleSceneLight<S : ISampleGenerator>(float3 posW, float3 v, RayMarchingSurface surface, inout S sg, inout LightSample ls)
{
    float weights[LIGHT_TYPES]; // 一般光源，环境光，自发光
#if USE_ANALYTIC_LIGHTS
    weights[0] = gScene.getLightCount() > 0 ? 1 : 0;
#else
    weights[0] = 0;
#endif
#if USE_ENV_MAP
    weights[1] = 1;
#else
    weights[1] = 0;
#endif
#if USE_EMISSIVE_LIGHTS
    weights[2] = 1;
#else
    weights[2] = 0;
#endif
    float totalWeights = weights[0] + weights[1] + weights[2];
    if (totalWeights <= 0)
        return false;

    float r = Next(sg) * totalWeights;
    uint selected = 3;
    for (int i = 0; i < LIGHT_TYPES; ++i)
    {
        if (weights[i] <= 0)
            continue;
        r -= weights[i];
        if (r <= 0)
        {
            selected = i;
            break;
        }
    }
    if (selected >= LIGHT_TYPES)
        return false;
    float selectionPdf = weights[selected] / totalWeights;

    bool valid = false;
    switch (selected)
    {
    case 0:
        valid = sampleGeneralLight(posW, v, sg, ls);
        break;
    case 1:
#if USE_ENV_MAP
        valid = sampleEnvMap(posW, v, surface, sg, ls);
#endif
        break;
    case 2:
#if USE_EMISSIVE_LIGHTS
        valid = sampleEmmisive(posW, v, sg, ls);
#endif
        break;
    }
    if (!valid)
        return false;
    ls.pdf *= selectionPdf;
    return true;
}
