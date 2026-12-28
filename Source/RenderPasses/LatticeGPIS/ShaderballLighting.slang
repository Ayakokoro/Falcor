// Shared one-sided emitter. Use the same frame for intersection and NEE.
static const float3 kShaderballCenter = float3(0.f, 5.f, 2.01f);
static const float3 kShaderballNormal = float3(0.f, -0.93969262f, 0.34202014f);
static const float3 kShaderballZ = float3(0.f, -0.34202014f, -0.93969262f);

float3 shaderballPoint(float2 uv, float side)
{
    float2 p = (uv - .5f) * side;
    return kShaderballCenter + float3(p.x,0,0) + p.y * kShaderballZ;
}

float3 shaderballEmission(float side)
{
    static const float invPi = 0.31830988618f;
    return float3(300.f, 300.f, 200.f) * (invPi / (side * side));
}

float shaderballPdf(float3 direction, float t, float side)
{
    return t*t / (side * side * max(abs(dot(direction, kShaderballNormal)), 1.e-20f));
}

float3 shaderballLight(float3 origin, float3 direction, out float lightDistance, float side = 5.f, float envScale = 1.f)
{
    static const float invPi = 0.31830988618f;
    float facing = dot(direction, kShaderballNormal);
    if (facing != 0.f)
    {
        float t = dot(kShaderballCenter - origin, kShaderballNormal) / facing;
        float3 offset = origin + t * direction - kShaderballCenter;
        if (t > 0.f && abs(offset.x) <= .5f * side && abs(dot(offset, kShaderballZ)) <= .5f * side)
        {
            lightDistance = t;
            return facing < 0.f ? shaderballEmission(side) : float3(0.f);
        }
    }
    lightDistance = 1.e30f;
    return float3(2.5f, 2.5f, 1.5f) * (envScale * 0.25f * invPi);
}
