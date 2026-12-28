#ifndef GPIS_ENVIRONMENT_SLANG
#define GPIS_ENVIRONMENT_SLANG
float gpisPowerWeight(float a, float b)
{
    // Scaling by max(a,b) avoids overflow for grazing area-light samples.
    if (b <= 0.f) return 1.f;
    float ratio = min(a,b) / max(a,b);
    float r2 = ratio * ratio;
    return (a >= b ? 1.f : r2) / (1.f + r2);
}

#if defined(GPIS_ENV_IMPORTANCE) || defined(RC_ENV_IMPORTANCE)
// Same equal-area luminance pyramid as Falcor's EnvMapSampler. These
// compute passes bind gSceneEnvMap directly, without a Scene parameter block.
struct GPISImportance
{
    SamplerState importanceSampler;
    Texture2D<float> importanceMap;
    float2 importanceInvDim;
    uint importanceBaseMip;
};
uniform GPISImportance gImportance;

float gpisEnvMean()
{
    return gImportance.importanceMap.Load(int3(0, 0, gImportance.importanceBaseMip));
}

float gpisEnvPdf(float3 d)
{
    float2 uv = ndir_to_oct_equal_area_unorm(gSceneEnvMap.toLocal(d));
    float w = gImportance.importanceMap.SampleLevel(gImportance.importanceSampler, uv, 0);
    float mean = gpisEnvMean();
    // The fallback uses the same equal-area map without importance warping.
    return mean > 1.e-30f ? max(w, 0.f) * .07957747155f / mean : .07957747155f;
}

uint gpisEnvSplit(inout float u, float a, float b)
{
    float p = a / max(a + b, 1.e-30f);
    bool right = u >= p;
    u = min(.99999994f, (right ? u - p : u) / max(1.e-30f, right ? 1.f - p : p));
    return uint(right);
}

float3 gpisSampleEnv(float2 random)
{
    if (gpisEnvMean() <= 1.e-30f) return gSceneEnvMap.toWorld(oct_to_ndir_equal_area_unorm(random));
    uint2 cell = 0;
    float u = random.x, v = random.y;
    [loop] for (int level = int(gImportance.importanceBaseMip) - 1; level >= 0; --level)
    {
        cell *= 2;
        float a = gImportance.importanceMap.Load(int3(cell,level));
        float b = gImportance.importanceMap.Load(int3(cell + uint2(1,0),level));
        float c = gImportance.importanceMap.Load(int3(cell + uint2(0,1),level));
        float e = gImportance.importanceMap.Load(int3(cell + 1,level));
        uint x = gpisEnvSplit(u, a + c, b + e);
        uint y = gpisEnvSplit(v, x == 0 ? a : b, x == 0 ? c : e);
        cell += uint2(x, y);
    }
    float2 uv = (float2(cell) + float2(u,v)) * gImportance.importanceInvDim;
    return gSceneEnvMap.toWorld(oct_to_ndir_equal_area_unorm(uv));
}
#endif
#endif
