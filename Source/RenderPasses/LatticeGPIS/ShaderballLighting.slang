// Shared reference lighting. Both renderers sample the same one-sided
// 5 x 5 emitter by continuing the reflected ray, with the same background.
float3 shaderballLight(float3 origin, float3 direction, out float lightDistance)
{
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
}
