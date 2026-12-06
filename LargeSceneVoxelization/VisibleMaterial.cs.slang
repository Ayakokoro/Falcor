#include "VisibleBakeShared.slang"

// Each group owns one 8x8 tile. The lanes project 16 polygons (4 possible
// fan triangles each) at a time. Only triangles overlapping the tile are
// tested, in input order, so the first owner wins ties just like the CPU.
struct DepthTriangle
{
    float3 a, b, c;
    uint2 first, last;
    float invDenominator;
};
groupshared DepthTriangle tileTriangles[64];
groupshared uint tileTriangleBits[2];

float rasterEdge(float2 a, float2 b, float2 p)
{
    precise float result = mad(p.x - a.x, b.y - a.y, -(p.y - a.y) * (b.x - a.x));
    return result;
}

// Preserve the CPU rasterizer's coordinate and depth evaluation order for
// overlapping slivers where one pixel can be the entire support of a lobe.
float depthDot(float3 a, float3 b)
{
    precise float result = mad(a.z, b.z, mad(a.y, b.y, a.x * b.x));
    return result;
}

float coordinateDot(float3 a, float3 b)
{
    precise float3 products = a * b;
    precise float result = (products.x + products.y) + products.z;
    return result;
}

float3 projectForDepth(float3 vertex, VisibleView view)
{
    return float3(coordinateDot(vertex, view.u), coordinateDot(vertex, view.w), -depthDot(vertex, view.direction));
}

uint2 rasterPixel(float2 p)
{
    return uint2(clamp(floor((p + 1.0f) / visiblePixelSize), 0.0f, float(visibleResolution - 1)));
}

void rasterView(uint nodeID, uint directionID, VisibleView view, uint2 tile, uint lane, bool enabled)
{
    uint2 pixel = tile + uint2(lane % 8, lane / 8);
    float2 point = -1.0f + (float2(pixel) + 0.5f) * visiblePixelSize;
    float bestDepth = asfloat(0x7f7fffffu);
    uint bestOwner = noOwner;
    VisibleNode node = nodes[nodeBase + nodeID];
    uint count = enabled ? node.count : 0;
    for (uint start = 0; start < count; start += 16)
    {
        if (lane < 2) tileTriangleBits[lane] = 0;
        GroupMemoryBarrierWithGroupSync();
        uint polyID = start + lane / 4;
        uint fan = 1 + lane % 4;
        if (polyID < count && fan + 1 < polygons[node.offset + polyID].vertexCount)
        {
            uint i = node.offset + polyID;
            DepthTriangle tri;
            tri.a = projectForDepth(polygons[i].vertices[0].xyz, view);
            tri.b = projectForDepth(polygons[i].vertices[fan].xyz, view);
            tri.c = projectForDepth(polygons[i].vertices[fan + 1].xyz, view);
            tri.first = rasterPixel(min(tri.a.xy, min(tri.b.xy, tri.c.xy)));
            tri.last = rasterPixel(max(tri.a.xy, max(tri.b.xy, tri.c.xy)));
            float denom = rasterEdge(tri.a.xy, tri.b.xy, tri.c.xy);
            if (abs(denom) >= 1e-8f && all(tri.first <= tile + 7) && all(tri.last >= tile))
            {
                // Refine the hardware reciprocal before comparing nearly coincident depths.
                float estimate = 1.0f / denom;
                precise float residual = mad(-estimate, denom, 1.0f);
                precise float inverse = mad(estimate, residual, estimate);
                tri.invDenominator = inverse;
                tileTriangles[lane] = tri;
                InterlockedOr(tileTriangleBits[lane / 32], 1u << (lane % 32));
            }
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint word = 0; word < 2; ++word)
        {
            uint bits = tileTriangleBits[word];
            while (bits != 0)
            {
                uint index = word * 32 + firstbitlow(bits);
                bits &= bits - 1;
                DepthTriangle tri = tileTriangles[index];
                if (any(pixel < tri.first) || any(pixel > tri.last)) continue;
                float3 edges = float3(rasterEdge(tri.b.xy, tri.c.xy, point),
                                      rasterEdge(tri.c.xy, tri.a.xy, point),
                                      rasterEdge(tri.a.xy, tri.b.xy, point));
                if (any(edges < -1e-6f) && any(edges > 1e-6f)) continue;
                precise float depth = depthDot(edges, float3(tri.a.z, tri.b.z, tri.c.z)) * tri.invDenominator;
                if (depth < bestDepth)
                {
                    bestDepth = depth;
                    bestOwner = start + index / 4;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    depthOwners[depthMapOffset(nodeID, directionID) + pixel.y * visibleResolution + pixel.x] =
        uint2(asuint(bestDepth), bestOwner);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rasterMaterial(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    float4 principal = nodes[nodeBase + group.z].directions[group.y];
    VisibleView view;
    view.direction = principal.xyz;
    view.u = nodes[nodeBase + group.z].rasterU[group.y].xyz;
    view.w = nodes[nodeBase + group.z].rasterW[group.y].xyz;
    rasterView(group.z, group.y, view, 8 * uint2(group.x % 8, group.x / 8), lane, principal.w > 0.0f);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rasterMask(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    VisibleView view = maskView(group.y);
    // PolygonRange::rasterizeDepth normalizes its basis normal once more.
    view = makeView(view.direction, normalizeOrZero(view.direction));
    rasterView(group.z, group.y, view, 8 * uint2(group.x % 8, group.x / 8), lane, true);
}

static const uint lobeCount = 8;
static const float pixelArea = visiblePixelSize * visiblePixelSize;

struct MaterialSum
{
    float3 normal, diffuse, specular;
    float roughness;
    uint samples;
    uint visibleByLobe[8];
};
groupshared MaterialSum partials[256];
groupshared uint viewAreas[8][8];
groupshared float fittedWeights[8];

void storeVector(uint at, float3 v)
{
    materialWords[at] = asuint(v.x);
    materialWords[at + 1] = asuint(v.y);
    materialWords[at + 2] = asuint(v.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void fitMaterial(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint nodeID = group.x;
    VisibleNode node = nodes[nodeBase + nodeID];
    uint k = lane / 32;
    uint part = lane % 32;
    MaterialSum local = {};
    if (node.directions[k].w > 0.0f)
    {
        uint start = depthMapOffset(nodeID, k);
        for (uint p = part; p < visiblePixels; p += 32)
        {
            uint id = depthOwners[start + p].y;
            if (id == noOwner) continue;
            VisibleSurface s = surfaces[node.offset + id];
            uint front = s.lobePair & 15u;
            uint back = (s.lobePair >> 4) & 15u;
            uint facing = dot(s.normalArea.xyz, node.directions[k].xyz) >= 0.0f ? front : back;
            ++local.visibleByLobe[facing];
            if (k != front && k != back) continue;
            local.normal += k == front ? s.normalArea.xyz : -s.normalArea.xyz;
            float3 color = s.baseColorRoughness.xyz;
            local.diffuse += lerp(color, float3(0), s.metalness);
            local.specular += lerp(float3(0.2f * 0.2f), color, s.metalness);
            local.roughness += s.baseColorRoughness.w;
            ++local.samples;
        }
    }
    partials[lane] = local;
    GroupMemoryBarrierWithGroupSync();

    float3 normal = 0.0f, diffuse = 0.0f, specular = 0.0f;
    float roughness = 0.0f;
    if (part == 0)
    {
        uint samples = 0;
        uint areas[8] = {};
        for (uint i = 0; i < 32; ++i)
        {
            MaterialSum p = partials[lane + i];
            normal += p.normal;
            diffuse += p.diffuse;
            specular += p.specular;
            roughness += p.roughness;
            samples += p.samples;
            [unroll] for (uint j = 0; j < 8; ++j) areas[j] += p.visibleByLobe[j];
        }
        [unroll] for (uint j = 0; j < 8; ++j) viewAreas[k][j] = areas[j];
        if (samples > 0)
        {
            normal = normalizeOrZero(normal);
            diffuse /= float(samples);
            specular /= float(samples);
            // A reciprocal multiply can round n/n one ULP above the valid roughness range.
            roughness = roughness == float(samples) ? 1.0f : roughness / float(samples);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (part == 0)
    {
        float numerator = 0.0f, denominator = 0.0f;
        for (uint m = 0; m < lobeCount; ++m)
        {
            if (node.directions[m].w <= 0.0f) continue;
            float cosine = max(0.0f, dot(normal, node.directions[m].xyz));
            numerator += cosine * (float(viewAreas[m][k]) * pixelArea);
            denominator += cosine * cosine;
        }
        fittedWeights[k] = denominator > 1e-8f ? max(0.0f, numerator / denominator) : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();
    uint record = (nodeBase + nodeID) * 90;
    if (part == 0)
    {
        float total = 0.0f;
        [unroll] for (uint m = 0; m < lobeCount; ++m) total += fittedWeights[m];
        uint lobe = record + k * 11;
        materialWords[lobe] = asuint(total > 0.0f ? fittedWeights[k] * (2.0f / total) : 0.0f);
        storeVector(lobe + 1, normal);
        materialWords[lobe + 4] = asuint(roughness);
        storeVector(lobe + 5, diffuse);
        storeVector(lobe + 8, specular);
    }
    if (lane == 0)
    {
        materialWords[record + 88] = asuint(node.cellCenter.w);
        materialWords[record + 89] = 1;
    }
}
