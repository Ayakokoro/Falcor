// Experimental spatial clipmap: interpolate the two source channels before
// applying the same density conversion and smooth union as CPU fieldNode().
// Derivatives entering and leaving decodeDensity are per local cell coordinate.
StructuredBuffer<float> gDensityMeanTable;
uniform float4 gTerrainProfile; // sigma, ell, blend width, surface enabled
uniform float3 gFogProfile;     // sigma, ell, sqrt(2*pi)*ell*extinctionScale
static const float kDensityVacuumTarget = 1.4867199409049055e-6f;

// Evaluate the selected mean on the log-spaced table built by createMeanTable.
// Both conversions use the Rice asymptote in the far negative tail.
float densityNormalizedMean(float r, out float logSlope)
{
    if (r >= 32.f)
    {
        float inv = 1.f / r;
        logSlope = -r - inv * (1.f - 3.f * inv * inv);
        return -r + inv * (1.f - inv * inv);
    }
    float index = (log2(r) + 20.f) * 256.f;
    uint i = min(uint(index), 6399u);
    float u = lerp(gDensityMeanTable[i], gDensityMeanTable[i + 1u], index - float(i));
#ifdef GPIS_CLOUD_STATIONARY_LUT
    // The fitted mean no longer satisfies the inverse Mills ratio derivative.
    logSlope = (gDensityMeanTable[i + 1u] - gDensityMeanTable[i]) * (256.f / log(2.f));
#else
    logSlope = -1.f / (r + u);
#endif
    return u;
}

float4 densityBackground(float distance)
{
    if (gTerrainProfile.w > 0.f) return float4(distance, gTerrainProfile.xy, 0.f);
    return float4(gFogProfile.x > 0.f ? 32.f * gFogProfile.x : 1.f, 0.f, gFogProfile.y, 1.f);
}

UnifiedFieldSample decodeDensity(UnifiedFieldSample raw)
{
    float d = raw.value.x, rho = raw.value.y;
    float target = rho * gFogProfile.z;
    float4 background = densityBackground(d);
    float4 value = background;
    float4 dDistance = float4(gTerrainProfile.w, 0.f, 0.f, 0.f);
    float4 dDensity = 0.f;
    if (target > kDensityVacuumTarget && gFogProfile.x > 0.f)
    {
        float logSlope;
        float u = densityNormalizedMean(target, logSlope);
        float du = logSlope / rho;
        float c = gFogProfile.x * u, dc = gFogProfile.x * du;
        float t = saturate((5.f - u) * .5f);
        float a = t * t * (3.f - 2.f * t);
        float da = -3.f * t * (1.f - t) * du;
        if (gTerrainProfile.w == 0.f)
        {
            value = float4(lerp(background.x, c, a), a * gFogProfile.x, gFogProfile.y, 1.f);
            dDensity = float4(a * dc + (c - background.x) * da, gFogProfile.x * da, 0.f, 0.f);
        }
        else
        {
            float width = gTerrainProfile.z;
            float h = saturate(.5f + .5f * (d - c) / width);
            float dh = h > 0.f && h < 1.f ? .5f / width : 0.f;
            float w = a * h;
            float cloud = c - width * (1.f - h);
            value = float4(lerp(d, cloud, w), lerp(gTerrainProfile.xy, gFogProfile.xy, w), w);
            // h is the derivative of the smooth minimum with respect to c.
            float3 dw = float3(gFogProfile.xy - gTerrainProfile.xy, 1.f);
            dDistance = float4(1.f - w, dw * (a * dh));
            dDensity = float4(w * dc + h * (cloud - d) * da, dw * (h * da - a * dh * dc));
        }
    }
    UnifiedFieldSample result;
    result.value = value;
    result.dx = dDistance * raw.dx.x + dDensity * raw.dx.y;
    result.dy = dDistance * raw.dy.x + dDensity * raw.dy.y;
    result.dz = dDistance * raw.dz.x + dDensity * raw.dz.y;
    return result;
}
