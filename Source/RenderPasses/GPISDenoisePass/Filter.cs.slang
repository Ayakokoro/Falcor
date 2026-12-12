// B-spline-like 3-tap kernel with holes. Both modes use identical strides,
// luminance statistics and spatial weights. Only 'guided' reads hit features.
struct Params
{
    uint2 size;
    uint samples, guided;
    uint stride, last;
    float strength, luminanceSigma;
};
ConstantBuffer<Params> CB;
Texture2D<float4> raw, source, hitInfo;
Texture2D<float4> moments, normalCloud, material;
Texture2D<float2> groundMetal;
RWTexture2D<float4> result;

float sqr(float x) { return x*x; }
float Y(float3 c) { return dot(c, float3(.2126f, .7152f, .0722f)); }

struct Guide
{
    float3 probabilities; // implicit field, ground, sky
    float depth, depthVar;
    float3 normal;
    float cloud, metal;
    float4 base;
};

Guide loadGuide(uint2 p)
{
    float4 m = moments[p];
    float2 gm = groundMetal[p];
    float invCount = 1.f / float(CB.samples);
    Guide g;
    g.probabilities = saturate(float3(m.w, gm.x, float(CB.samples) - m.w - gm.x) * invCount);
    g.depth = m.y;
    g.depthVar = max(0.f, m.z) / max(1.f, m.w-1.f);
    float4 nc = normalCloud[p] / max(1.f, m.w);
    g.normal = nc.xyz;
    g.cloud = nc.w;
    // Average over finite hits (ground included), without darkening edges with misses.
    float invSurface = 1.f / max(1.f, m.w + gm.x);
    g.base = material[p] * invSurface;
    g.metal = gm.y * invSurface;
    return g;
}

float agreement(Guide a, Guide b)
{
    const float invCount = 1.f / float(CB.samples);
    float3 dp = a.probabilities - b.probabilities;
    float penalty = dot(dp, dp) / (.045f + .23f*invCount);
    float implicitWeight = min(a.probabilities.x, b.probabilities.x);
    float overlap = min(1.f - a.probabilities.z, 1.f - b.probabilities.z);
    float4 db = a.base - b.base;
    penalty += overlap * (dot(db.xyz, db.xyz) / (.013f + .026f*invCount)
                       + (db.w*db.w + sqr(a.metal-b.metal)) / .08f);
    if (implicitWeight > 0.f)
    {
        // Let depth spread broaden the edge test. The relative tolerance
        // accounts for smooth slopes across a wider wavelet footprint.
        float width = (.005f * float(CB.stride) + .008f * invCount) * max(a.depth,b.depth);
        float dz = sqr(a.depth-b.depth) / max(1.e-12f, a.depthVar+b.depthVar+sqr(width));
        float3 dn = a.normal-b.normal;
        // For unit normals, trace(Cov[n]) = 1 - |E[n]|^2. With very few
        // samples this estimate is biased low, so relax the angular test.
        float spread = max(0.f, 2.f-dot(a.normal,a.normal)-dot(b.normal,b.normal));
        float dn2 = dot(dn,dn) / (sqr(.09f+.16f*min(a.base.w,b.base.w)) + .32f*invCount + .38f*spread);
        float cloud = max(a.cloud,b.cloud);
        penalty += implicitWeight * (lerp(1.f, .18f, cloud) * (dz+dn2) + sqr(a.cloud-b.cloud)/.065f);
    }
    // The guide itself is a random observation. A binary cloud hit in the
    // first few samples is especially weak evidence for a spatial boundary.
    // Blend with a color-only prior for nearby taps and decay that prior
    // with both increasing observations and increasing tap distance.
    float cloud = max(a.cloud, b.cloud);
    float prior = lerp(.55f, 16.f, cloud) / float(CB.stride);
    float confidence = float(CB.samples) / (float(CB.samples) + prior);
    return lerp(1.f, exp(-.5f * penalty), confidence);
}

float variance(uint2 p, float4 value, float y)
{
    if (CB.stride > 1u) return value.a;
    // A single path has no measurable per-pixel variance. Start with a
    // relative noise scale, then use the sample variance of the mean.
    if (CB.samples == 1u) return sqr(.65f*y+.015f);
    float count = float(CB.samples);
    return (max(0.f, moments[p].x) / (count-1.f) + sqr(.12f*y+.008f)) / count;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint2 p = tid.xy;
    if (any(p >= CB.size)) return;
    float4 center = source[p];
    if (hitInfo[p].w > .5f || CB.strength == 0.f)
    {
        result[p] = raw[p];
        return;
    }

    float yc = Y(center.rgb);
    float vc = variance(p, center, yc);
    Guide guide = {};
    if (CB.guided != 0u) guide = loadGuide(p);
    float3 rgb = center.rgb;
    float varianceSum = vc;
    float total = 1.f;
    [loop] for (int y = -1; y <= 1; ++y)
    {
        [loop] for (int x = -1; x <= 1; ++x)
        {
            if (x == 0 && y == 0) continue;
            int2 pos = int2(p) + int(CB.stride) * int2(x,y);
            if (any(pos < 0) || any(pos >= int2(CB.size))) continue;
            uint2 q = uint2(pos);
            float4 value = source[q];
            float yn = Y(value.rgb);
            float vn = variance(q, value, yn);
            float spatial = x == 0 || y == 0 ? .5f : .25f;
            float w = spatial * exp(-.5f * sqr(yc-yn) / max(1.e-12f, sqr(CB.luminanceSigma)*(vc+vn)));
            if (CB.guided != 0u) w *= agreement(guide, loadGuide(q));
            total += w;
            rgb += w * value.rgb;
            varianceSum += w*w * vn;
        }
    }
    rgb /= total;
    // Only scratch textures carry variance in alpha.
    float4 original = raw[p];
    result[p] = CB.last != 0u ? float4(lerp(original.rgb, rgb, CB.strength), original.a)
                               : float4(rgb, varianceSum / (total*total));
}

