#pragma once
// Isolated experiment using the transfer plugin's existing 4-byte structured
// buffer. GPU payloads have VBM1 layout (16 directions each per 32 samples).
StructuredBuffer<uint> jointData;
Texture3D<float4> jointBasis;
SamplerState jointSampler;

float3 jointDirection(uint id)
{
    uint j = 3 * id;
    return asfloat(uint3(jointData[j], jointData[j + 1], jointData[j + 2]));
}

float densityVisibility(VisibilityMaskPair pair, VisibilityMaskTaps incident,
    VisibilityMaskTaps outgoing, uint first, uint samples, uint k, uint count)
{
    if (countbits(pair.metadata & 255u) != count || (pair.metadata & (256u << k)) == 0u)
        return 1.f;
    uint begin = samples * k / count;
    uint end = samples * (k+1) / count;
    float2 totals = 0.f;
    [loop] for (uint word = begin/32; word <= (end-1)/32; ++word)
    {
        uint base = word*32;
        uint lo = max(base,begin) - base;
        uint hi = min(base+32,end) - base;
        uint bits = (0xffffffffu >> (32 - (hi-lo))) << lo;
        uint offset = first + word * kVisibilityMaskDirectionCount;
        uint4 mi, mo;
        [unroll] for (uint t = 0; t < 4; ++t)
        {
            mi[t] = jointData[offset + incident.ids[t]];
            mo[t] = jointData[offset + outgoing.ids[t]];
        }
        totals += visibilityMaskCounts(pair, mi, mo, bits);
    }
    return totals.y > 1.e-12f ? saturate(totals.x/totals.y) : 1.f;
}

float3 jointSurface(RayMarchingSurface surface, HitResult hit, float3 l, float3 v, float3 h)
{
    // Keep the unused transfer plugin's bindings in the reflection layout.
    if (jointMode > 3) return jointBasis.SampleLevel(jointSampler, float3(0), 0).rgb;
    float total = surface.frontWeightSum(v);
    if (total <= 0.f) return 0.f;
    uint method = jointMode;
    bool bypass = false;
    if (jointData[19] != 0)
    {
        bool dense = jointData[jointData[19] + hit.payload.localIndex] != 0;
        bypass = dense && method == 1;
        if (!dense) method = 1;
    }
    uint samples = method == 1 ? 32u : method == 2 ? 128u : 512u;
    uint stride = 1 + kVisibilityMaskDirectionCount * (samples/32);
    uint first = jointData[15u+method] + hit.payload.localIndex * stride;
    VisibilityMaskTaps incident = visibilityMaskTaps(localDirection(hit,l));
    VisibilityMaskTaps outgoing = visibilityMaskTaps(localDirection(hit,v));
    VisibilityMaskPair pair = makeVisibilityMaskPair(incident, outgoing, jointData[first + stride - 1]);
    float3 sum = 0.f;
    for (uint i=0; i<surface.lobeCount; ++i)
    {
        float projected = surface.projectedWeight(i,v);
        if (projected <= 0.f || dot(surface.lobes[i].n,l) <= 0.f) continue;
        float factor = bypass ? 1.f : densityVisibility(pair, incident, outgoing, first, samples, i, surface.lobeCount);
        sum += (projected/total)*surface.lobes[i].eval(l,v,h)*factor;
    }
    return sum;
}
