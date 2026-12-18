// Two independent 1D kernel realizations. These quantities all belong to
// the *same* accepted hit. No new intersection or view-dependent UV lookup.
StructuredBuffer<uint> gJointMaterial;
uniform uint gJointMaterialMode;

// Six consecutive halves are two RGB columns. Keep the material stream
// separate from geometry, including during octree and majorant construction.
void jointColumns(uint start, out float3 a, out float3 b)
{
    uint3 v = uint3(gJointMaterial[start], gJointMaterial[start+1], gJointMaterial[start+2]);
    float3 lo = f16tof32(v & 0xffffu);
    float3 hi = f16tof32(v >> 16);
    a = float3(lo.x, hi.x, lo.y);
    b = float3(hi.y, lo.z, hi.z);
}

float3 jointAlbedo(SdfMaterialHit hit, uint seed)
{
    int3 cell = clamp(int3(floor(hit.indexPoint)), 0, int3(gJointShape) - 2);
    float3 f = saturate(hit.indexPoint - float3(cell));
    float3 z = 0.f;
    if (gJointMaterialMode == 2u)
    {
        uint key = latticeHash(seed ^ 0x35d0a7c9u);
        z = float3(latticeGaussianPair(0, key), latticeGaussianPair(1, key).x);
    }
    float h = gField.clipLevels[0].w;
    float4 s = float4((-hit.mean - hit.longValue) / h, hit.residualGradient - hit.longGradient);
    float4 l = float4(hit.longValue / h, hit.longGradient);
    float3 sum = 0.f;
    float mass = 0.f;
    [loop] for (int j = 0; j < 8; ++j)
    {
        float w = jointWeight(j, f);
        if (w <= 0.f) continue;
        uint id = jointNodeId(cell + jointCorner(j));
        if (id >= kJointInside) continue;
        uint start = 18u * id;
        float3 mean, u, a, b;
        jointColumns(start, mean, u);
        if (gJointMaterialMode == 0u) u = mean;
        else
        {
            jointColumns(start+3, a, b);
            u += s.x * a + s.y * b;
            jointColumns(start+6, a, b);
            u += s.z * a + s.w * b;
            jointColumns(start+9, a, b);
            u += l.x * a + l.y * b;
            jointColumns(start+12, a, b);
            u += l.z * a + l.w * b;
            if (gJointMaterialMode == 2u)
            {
                // diag, then entries (10, 20, 21) of the lower factor.
                jointColumns(start+15, a, b);
                u += a*z + float3(0.f, b.x*z.x, dot(b.yz, z.xy));
            }
        }
        // With shared features and z this is trilinear interpolation of
        // the coefficients and lower factor, before the nonlinear decode.
        sum += w * u;
        mass += w;
    }
    if (mass <= 0.f) return gField.objectColor[0].rgb;
    float3 value = sum / mass;
    return gJointMaterialMode == 0u ? value : 1.f / (1.f + exp(-clamp(value, -20.f, 20.f)));
}
