// One group computes one octahedral texel. Each lane owns a 64-pixel
// scanline for one of the four directions, including the union over polygons.
struct PolygonRange
{
    uint offset;
    uint count;
};

struct ProjectionPolygon
{
    float4 vertices[6]; // Relative to the center of the cell at this LOD.
    float4 normalArea;   // Unit normal.xyz and Polygon::calcArea() in w.
    uint vertexCount;
    uint padding0;
    uint padding1;
    uint padding2;
};

StructuredBuffer<PolygonRange> ranges;
StructuredBuffer<ProjectionPolygon> polygons;
RWStructuredBuffer<float> coefficients;

cbuffer params
{
    uint nodeCount;
};

static const uint resolution = 64;
static const uint texelCount = 16;
static const uint directionCount = 4;
static const float pixelSize = 2.0f / float(resolution);

groupshared uint rowHits[resolution * directionCount];
groupshared float totalByDirection[directionCount];

float3 directionInTexel(uint texel, uint sampleIndex)
{
    float2 hammersley = float2(float(sampleIndex) * 0.25f, float(reversebits(sampleIndex)) * 2.3283064365386963e-10f);
    float2 uv = (float2(texel % 4, texel / 4) + hammersley) * 0.25f;
    float2 s = uv * 2.0f - 1.0f;
    float2 p = 0.5f * float2(s.x + s.y, s.y - s.x);
    return normalize(float3(p, max(1.0f - abs(p.x) - abs(p.y), 0.0f)));
}

float edge(float2 a, float2 b, float2 p)
{
    return (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x);
}

void rasterizeRow(float2 a, float2 b, float2 c, uint row, inout uint2 mask)
{
    const float epsilon = 1e-6f;
    float2 lower = min(a, min(b, c));
    float2 upper = max(a, max(b, c));
    uint2 first = uint2(clamp(floor((lower + 1.0f) / pixelSize), 0.0f, float(resolution - 1)));
    uint2 last = uint2(clamp(floor((upper + 1.0f) / pixelSize), 0.0f, float(resolution - 1)));
    if (row < first.y || row > last.y) return;

    float y = -1.0f + (float(row) + 0.5f) * pixelSize;
    for (uint x = first.x; x <= last.x; ++x)
    {
        float2 p = float2(-1.0f + (float(x) + 0.5f) * pixelSize, y);
        float3 e = float3(edge(a, b, p), edge(b, c, p), edge(c, a, p));
        if (!(any(e < -epsilon) && any(e > epsilon)))
            mask[x >> 5] |= 1u << (x & 31);
    }
}

float2 projectVertex(float3 v, float3 u, float3 w)
{
    return float2(dot(v, u), dot(v, w));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    if (group.y >= nodeCount || group.x >= texelCount) return;
    uint sampleIndex = lane / resolution;
    uint row = lane % resolution;
    float3 direction = directionInTexel(group.x, sampleIndex);
    float3 v = normalize(direction);
    float3 axis = abs(v.z) < 0.999f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 u = normalize(cross(axis, v));
    float3 w = normalize(cross(v, u));

    PolygonRange range = ranges[group.y];
    uint2 mask = uint2(0);
    float total = 0.0f;
    for (uint i = range.offset; i < range.offset + range.count; ++i)
    {
        if (row == 0)
        {
            float4 normalArea = polygons[i].normalArea;
            total += normalArea.w * abs(dot(direction, normalArea.xyz));
        }
        uint count = polygons[i].vertexCount;
        if (count < 3) continue;
        float2 a = projectVertex(polygons[i].vertices[0].xyz, u, w);
        float2 b = projectVertex(polygons[i].vertices[1].xyz, u, w);
        for (uint k = 2; k < count; ++k)
        {
            float2 c = projectVertex(polygons[i].vertices[k].xyz, u, w);
            rasterizeRow(a, b, c, row, mask);
            b = c;
        }
    }

    rowHits[lane] = countbits(mask.x) + countbits(mask.y);
    if (row == 0) totalByDirection[sampleIndex] = total;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 32)
    {
        uint hits = rowHits[lane];
        [unroll]
        for (uint i = 32; i < resolution * directionCount; i += 32)
            hits += rowHits[lane + i];
        rowHits[lane] = hits;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        uint hits = 0;
        [unroll]
        for (uint i = 0; i < 32; ++i) hits += rowHits[i];
        float totalArea = 0.0f;
        [unroll]
        for (uint i = 0; i < directionCount; ++i) totalArea += totalByDirection[i];
        uint index = group.y * (2 * texelCount) + group.x;
        coefficients[index] = float(hits) * (pixelSize * pixelSize / float(directionCount));
        coefficients[index + texelCount] = totalArea / float(directionCount);
    }
}
