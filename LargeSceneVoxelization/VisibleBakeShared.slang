#pragma once

struct VisibleNode
{
    uint offset, count, seed, padding;
    float4 cellCenter; // xyz = cell center, w = total surface area
    float4 directions[8]; // xyz = principal material direction, w = surface area in that lobe
    float4 rasterU[8], rasterW[8];
};

struct ProjectionPolygon
{
    float4 vertices[6]; // Relative to cellCenter.
    float4 normal;
    uint vertexCount, padding0, padding1, padding2;
};

struct VisibleSurface
{
    float4 normalArea;
    float4 baseColorRoughness;
    float metalness;
    uint lobePair, sortedIndex, padding;
    float4 fanAreas;
};

StructuredBuffer<VisibleNode> nodes;
StructuredBuffer<ProjectionPolygon> polygons;
StructuredBuffer<VisibleSurface> surfaces;
RWStructuredBuffer<uint2> depthOwners; // float depth (asuint), node-local polygon index
RWStructuredBuffer<uint> materialWords; // VisibleMaterialFile::Data, 90 words per node
cbuffer params
{
    uint nodeBase; // Window starts here in the uploaded batch; depthOwners is window-local.
};

static const uint visibleResolution = 64;
static const uint visiblePixels = visibleResolution * visibleResolution;
static const float visiblePixelSize = 2.0f / float(visibleResolution);
static const uint noOwner = 0xffffffffu;
#ifndef LSV_MASK_RESOLUTION
#define LSV_MASK_RESOLUTION 4
#endif
static const uint maskResolution = LSV_MASK_RESOLUTION;
static const uint directionCount = maskResolution * maskResolution;
#if defined(LSV_MASK_PAIRED)
static const uint selectionOffset = directionCount;
static const uint selectionCount = 16;
#else
static const uint selectionOffset = 0;
static const uint selectionCount = directionCount;
#endif
static const uint projectionCount = selectionOffset + selectionCount;

struct VisibleView
{
    float3 direction, u, w;
};

float3 normalizeOrZero(float3 n)
{
    float norm = length(n);
    return norm > 0.0f ? n / norm : float3(0);
}

VisibleView makeView(float3 direction, float3 basisNormal)
{
    VisibleView result;
    result.direction = direction;
    float3 axis = abs(basisNormal.z) < 0.999f ? float3(0, 0, 1) : float3(1, 0, 0);
    result.u = normalizeOrZero(cross(axis, basisNormal));
    result.w = normalizeOrZero(cross(basisNormal, result.u));
    return result;
}

// Full-sphere octahedral texel centers used by VisibilityMask::direction.
VisibleView maskView(uint d)
{
    uint res = maskResolution;
#if defined(LSV_MASK_PAIRED)
    if (d >= selectionOffset) { d -= selectionOffset; res = 4; }
#endif
    float2 xy = (float2(d % res, d / res) + 0.5f) * (2.0f / res) - 1.0f;
    float z = 1.0f - abs(xy.x) - abs(xy.y);
    if (z < 0.0f)
        xy = (1.0f - abs(xy.yx)) * float2(xy.x >= 0.0f ? 1.0f : -1.0f,
                                            xy.y >= 0.0f ? 1.0f : -1.0f);
    float3 direction = normalizeOrZero(float3(xy, z));
    return makeView(direction, direction);
}

uint depthMapOffset(uint node, uint direction)
{
    return (node * projectionCount + direction) * visiblePixels;
}
