// JGP1 node directory shared by tracing, octree classification and majorant construction.
// A block with no allocated nodes still knows the signs of its 64 background samples.
struct JointPage
{
    uint first;
    uint2 mask;
    uint2 interior;
};
struct JointGeometry
{
    float4 field; // mean, sigma, angle, conservative shortest local length
    float4 shortQ, longQ, crossQ;
};
StructuredBuffer<JointPage> gJointPages;
StructuredBuffer<JointGeometry> gJointGeometry;
uniform uint3 gJointShape;
uniform float3 gJointBackground; // |mean|, sigma, max length
uniform float2 gJointMinLength;
static const uint kJointOutside = 0xffffffffu;
static const uint kJointInside = 0xfffffffeu;
// Suffixes of the normalized field (mu/sigma) with tighter fixed delta bounds.
static const float3 kJointCuts = float3(-8.f, -3.f, 2.f);

#ifdef GPIS_JOINT_CLIP
// Normal of the entry face of a specimen cut from a larger random field.
float3 jointEntryNormal(float3 p, float3 direction)
{
    float3 d = abs(select(direction > 0.f, p, float3(gJointShape - 1u) - p));
    d = select(direction == 0.f, float3(1.e30f), d);
    uint axis = d.x <= min(d.y, d.z) ? 0u : (d.y <= d.z ? 1u : 2u);
    float3 n = 0.f;
    n[axis] = direction[axis] < 0.f ? 1.f : -1.f;
    return n;
}
#endif

uint jointNodeId(int3 node)
{
    uint3 p = uint3(node);
    uint3 block = p >> 2;
    uint3 dims = (gJointShape + 3u) >> 2;
    JointPage page = gJointPages[block.x + dims.x * (block.y + dims.y * block.z)];
    uint slot = (p.x & 3u) + ((p.y & 3u) << 2) + ((p.z & 3u) << 4);
    uint word = slot >> 5;
    uint bit = 1u << (slot & 31u);
    uint mask = page.mask[word];
    if ((mask & bit) == 0u)
        return (page.interior[word] & bit) != 0u ? kJointInside : kJointOutside;
    return page.first + (word != 0u ? countbits(page.mask.x) : 0u) + countbits(mask & (bit - 1u));
}

JointGeometry jointNode(int3 node)
{
    uint id = jointNodeId(node);
    if (id < kJointInside) return gJointGeometry[id];
    JointGeometry bg;
    // The background is out of band, with a precision no larger than
    // either active precision along any direction.
    bg.field = float4(id == kJointInside ? -gJointBackground.x : gJointBackground.x, gJointBackground.y,
                      0.f, gJointBackground.z);
    float q = 1.f / (gJointBackground.z * gJointBackground.z);
    bg.shortQ = float4(q.xxx, 0.f);
    bg.longQ = bg.shortQ;
    bg.crossQ = 0.f;
    return bg;
}

float2 jointProject(JointGeometry p, float3 d)
{
    float4 factors = float4(d * d, 2.f * d.x * d.y);
    float2 crossFactors = 2.f * d.z * d.xy;
    return float2(dot(p.shortQ, factors) + dot(p.crossQ.xy, crossFactors),
                  dot(p.longQ, factors) + dot(p.crossQ.zw, crossFactors));
}

float jointWeight(int corner, float3 f)
{
    float3 w = float3((corner & 1) != 0 ? f.x : 1.f - f.x,
                      (corner & 2) != 0 ? f.y : 1.f - f.y,
                      (corner & 4) != 0 ? f.z : 1.f - f.z);
    return w.x * w.y * w.z;
}

int3 jointCorner(int j) { return int3(j & 1, (j >> 1) & 1, j >> 2); }

JointGeometry jointInterpolate(int3 cell, float3 f)
{
    JointGeometry field = {};
    [loop] for (int j = 0; j < 8; ++j)
    {
        JointGeometry p = jointNode(cell + jointCorner(j));
        float w = jointWeight(j, f);
        field.field += w * p.field;
        field.shortQ += w * p.shortQ;
        field.longQ += w * p.longQ;
        field.crossQ += w * p.crossQ;
    }
    return field;
}
