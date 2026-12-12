// Shared by the spatial GPIS and triangle/volume path tracer.
float skyNoise(float2 p)
{
    int2 i = int2(floor(p));
    float2 t = smoothstep(0.f, 1.f, frac(p));
    uint key = uint(i.x) + uint(i.y) * 3571u;
    float a = lerp(float(latticeHash(key)), float(latticeHash(key + 1u)), t.x);
    float b = lerp(float(latticeHash(key + 3571u)), float(latticeHash(key + 3572u)), t.x);
    return lerp(a, b, t.y) * (1.f / 4294967296.f);
}

// Artistic camera background. Only the explicitly sampled directional light
// illuminates the scene from the solar disk, including on indirect bounces.
float3 sunriseBackground(float3 direction)
{
    float r = length(direction - CB.gSunDirection);
    float h = max(direction.y, 0.f);
    float3 sky = lerp(float3(1.65f, .64f, .31f), float3(.68f, .28f, .35f), smoothstep(.01f, .09f, h));
    sky = lerp(sky, float3(.095f, .24f, .54f), smoothstep(.075f, .235f, h));
    // Thin, wind-stretched streaks in the distant sky, fixed to world directions.
    float2 p = float2(dot(direction.xz, float2(6.f, 8.f)), h * 57.f + 2.5f * direction.x);
    p.y += skyNoise(.65f * p) * .9f;
    float streaks = .55f * skyNoise(p) + .3f * skyNoise(2.4f * p) + .15f * skyNoise(5.5f * p);
    float tint = smoothstep(.52f, .84f, streaks) * smoothstep(.02f, .11f, h) * (1.f - smoothstep(.14f, .32f, h));
    sky += tint * float3(.29f, .095f, .04f);
    sky = lerp(sky, float3(.14f, .14f, .23f), smoothstep(.01f, .28f, -direction.y));
    float glow = .21f * exp(-8.f * r) + .60f * exp(-32.f * r);
    float disk = 1.f - smoothstep(.015f, .017f, r);
    return CB.gSunSkyScale * sky + CB.gSunIrradiance * (glow * float3(1.f, .78f, .45f) + disk * 4.f);
}

float3 sunriseIndirect(float3 direction, float sky)
{
    float3 indirect = lerp(float3(.065f, .044f, .105f), float3(.37f, .54f, .88f), sky);
    float r = length(direction - CB.gSunDirection);
    return CB.gSunSkyScale * indirect + CB.gSunIrradiance * (.21f * exp(-8.f * r));
}

void sunriseHaze(float3 direction, float distance, float diagonal, inout float3 radiance, inout float3 throughput)
{
    float depth = distance / max(1.e-5f, diagonal);
    float fog = 1.f - exp(-1.05f * depth * depth);
    float glow = exp(-5.5f * length(direction - CB.gSunDirection));
    float3 air = CB.gSunSkyScale * float3(.42f, .44f, .76f) + glow * CB.gSunIrradiance * .18f;
    radiance += throughput * fog * air;
    throughput *= 1.f - fog;
}
