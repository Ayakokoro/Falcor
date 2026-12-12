// Exactly one independent GPIS path per pixel and frame. A zero count
// overwrites all statistics, including the cases with no implicit hits.
struct Params
{
    uint2 size;
    uint previous;
};
ConstantBuffer<Params> CB;
Texture2D<float4> color, normalDepth, albedoRoughness, hitInfo;
RWTexture2D<float4> sum, raw;
RWTexture2D<float4> moments;     // luminance M2, conditional depth mean, depth M2, hit count
RWTexture2D<float4> normalCloud; // sum of hit normals and cloud weights
RWTexture2D<float4> material;    // sum of (albedo, roughness), including the ground
RWTexture2D<float2> groundMetal; // ground count, sum of metallic

float Y(float3 c) { return dot(c, float3(.2126f, .7152f, .0722f)); }

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 p = tid.xy;
    if (any(p >= CB.size)) return;
    float4 c = color[p], nd = normalDepth[p], info = hitInfo[p];
    bool keep = CB.previous > 0;
    float4 s = keep ? sum[p] : float4(0.f);
    float4 m = keep ? moments[p] : float4(0.f);
    float4 n = keep ? normalCloud[p] : float4(0.f);
    float4 a = keep ? material[p] : float4(0.f);
    float2 g = keep ? groundMetal[p] : float2(0.f);
    float prevY = Y(s.rgb) / max(1.f, float(CB.previous));
    s += c;
    float4 mean = s / float(CB.previous + 1);
    float y = Y(c.rgb);
    m.x += (y - prevY) * (y - Y(mean.rgb));

    // Welford depth update only on GPIS hits. A sky sample must not
    // introduce a fictional depth or shrink the conditional mean normal.
    if (info.x > .5f)
    {
        m.w += 1.f;
        float delta = nd.w - m.y;
        m.y += delta / m.w;
        m.z += delta * (nd.w - m.y);
        n += float4(nd.xyz, info.y);
    }
    else if (nd.w >= 0.f) g.x += 1.f;
    a += albedoRoughness[p];
    g.y += info.z;
    sum[p] = s;
    raw[p] = mean;
    moments[p] = m;
    normalCloud[p] = n;
    material[p] = a;
    groundMetal[p] = g;
}

