// One group computes one coefficient of one node's 4 x 4 octahedral table.
// The four directions per texel each receive 16 lanes to count disk-ray hits.
struct ProjectionNode
{
    float4 center;
    float4 row0;
    float4 row1;
    float4 row2;
    int4 cell;
};

StructuredBuffer<ProjectionNode> nodes;
RWStructuredBuffer<float> coefficients;

cbuffer params
{
    uint nodeCount;
    uint sampleFrequency;
};

static const uint texelCount = 16;
static const uint lanesPerDirection = 16;
static const float projectionCircleArea = 2.35619449f;
groupshared uint partialHits[64];

float2 hammersley(uint index, uint count)
{
    return float2(float(index) / float(count), float(reversebits(index)) * 2.3283064365386963e-10f);
}

float3 directionInTexel(uint texel, uint subSample)
{
    float2 uv = (float2(texel % 4, texel / 4) + hammersley(subSample, 4)) * 0.25f;
    float2 s = uv * 2.0f - 1.0f;
    float2 p = 0.5f * float2(s.x + s.y, s.y - s.x);
    return normalize(float3(p, max(1.0f - abs(p.x) - abs(p.y), 0.0f)));
}

float projectionDot(float3 x, float3 y)
{
    // Preserve the x/y/z accumulation order for ill-conditioned, thin ellipsoids.
    // Reassociating these products can flip near-tangent ray hits.
    precise float result = mad(x.z, y.z, mad(x.y, y.y, x.x * y.x));
    return result;
}

float3 applyMatrix(ProjectionNode node, float3 v)
{
    return float3(projectionDot(node.row0.xyz, v), projectionDot(node.row1.xyz, v), projectionDot(node.row2.xyz, v));
}

// Same clipped-segment quadratic, including the boundary rule, as Ellipsoid.h.
bool intersectsSegment(ProjectionNode node, float3 from, float3 to)
{
    float3 v = to - from;
    float3 f = from - node.center.xyz;
    float3 bf = applyMatrix(node, f);
    float a = projectionDot(v, applyMatrix(node, v));
    float halfB = projectionDot(v, bf);
    float c = projectionDot(f, bf) - 1.0f;
    if (a <= 0.0f)
    {
        float minimum = min(c, a + 2.0f * halfB + c);
        return minimum <= 0.0f && isfinite(minimum);
    }
    float ac = a * c;
    if (halfB * halfB - ac < 0.0f) return false;
    float scaledT = clamp(-halfB, 0.0f, a);
    float minimum = ac + scaledT * (2.0f * halfB + scaledT);
    if (minimum == 0.0f)
    {
        float b = 2.0f * halfB;
        float discriminant = b * b - 4.0f * a * c;
        if (discriminant < 0.0f) return false;
        float root = sqrt(discriminant);
        return max(0.0f, (-b - root) / (2.0f * a)) <= min(1.0f, (-b + root) / (2.0f * a));
    }
    return minimum < 0.0f && isfinite(minimum);
}

bool rayHits(ProjectionNode node, float3 direction, float3 u, float3 w, uint sampleIndex)
{
    const float radius = 0.8660254f;
    float2 disk = hammersley(sampleIndex, sampleFrequency);
    float angle = 6.283185307179586f * disk.y;
    float2 offset = (sqrt(disk.x) * float2(cos(angle), sin(angle))) * radius;
    float height = sqrt(max(0.0f, radius * radius - offset.x * offset.x - offset.y * offset.y));

    // The CPU forms and clips the segment in grid coordinates before converting
    // to node-local space. Preserve the rounding of those points on large grids.
    float3 cellMin = float3(node.cell.xyz);
    precise float3 origin = (height * direction + offset.x * u + offset.y * w) + (cellMin + 0.5f);
    precise float3 end = origin - 2.0f * direction;
    precise float3 delta = end - origin;
    float enter = 0.0f;
    float exit = 1.0f;
    [unroll]
    for (uint axis = 0; axis < 3; ++axis)
    {
        if (abs(delta[axis]) < 1e-12f)
        {
            if (origin[axis] < cellMin[axis] || origin[axis] > cellMin[axis] + 1.0f) return false;
        }
        else
        {
            float low = (cellMin[axis] - origin[axis]) / delta[axis];
            float high = (cellMin[axis] + 1.0f - origin[axis]) / delta[axis];
            enter = max(enter, min(low, high));
            exit = min(exit, max(low, high));
        }
    }
    if (enter > exit) return false;
    precise float3 from = (origin + enter * delta) - cellMin;
    precise float3 to = (origin + exit * delta) - cellMin;
    return intersectsSegment(node, from, to);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (group.y >= nodeCount) return;
    ProjectionNode node = nodes[group.y];
    float3 direction = directionInTexel(group.x, lane / lanesPerDirection);
    float3 axis = abs(direction.z) < 0.999f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 u = normalize(cross(axis, direction));
    float3 w = normalize(cross(direction, u));

    uint first = lane % lanesPerDirection;
    uint samples = sampleFrequency / lanesPerDirection + uint(first < sampleFrequency % lanesPerDirection);
    uint hits = 0;
    for (uint i = 0; i < samples; ++i)
        hits += uint(rayHits(node, direction, u, w, first + i * lanesPerDirection));
    partialHits[lane] = hits;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint stride = lanesPerDirection / 2; stride > 0; stride >>= 1)
    {
        if (first < stride) partialHits[lane] += partialHits[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
    {
        float area = 0.0f;
        [unroll]
        for (uint i = 0; i < 4; ++i)
            area += projectionCircleArea * float(partialHits[i * lanesPerDirection]) / float(sampleFrequency);
        coefficients[group.y * texelCount + group.x] = area * 0.25f;
    }
}
