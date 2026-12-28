// Shared layout for static bounds, realization generation and ray queries.
#define GPIS_MESH_CLIPMAP 1
#define GPIS_UNIFIED_FIELD 1
#define GPIS_TABULATED 1
#define GPIS_SDF_LOD 1
#define GPIS_BAKED_MATERIAL 1
#include "GPISCameraRay.slang"
#include "SdfField.slang"

struct RCTile
{
    float3 origin;
    float gradBound;
    uint n;
    uint objectID;
    uint cornerBase;
    uint voxelBase;
};

uint rcIndex(uint3 p, uint n) { return p.x + n * (p.y + n * p.z); }
uint3 rcCoord(uint index, uint n)
{
    uint yz = index / n;
    return uint3(index - n * yz, yz % n, yz / n);
}

SamplerState gLinear;

// Grids with a single texel on a parameter axis broadcast via clamp sampling.
float2 rcParametersLocal(float3 local, uint objectID)
{
    float4 object = gField.clipLevels[objectID];
    float3 uv = (local / object.w + .5f) / float3(gField.objectCells[objectID].xyz + 1);
    if (objectID == 0)
        return float2(gField.sigma0.SampleLevel(gLinear, uv, 0), gField.ell0.SampleLevel(gLinear, uv, 0));
    return float2(gField.sigma1.SampleLevel(gLinear, uv, 0), gField.ell1.SampleLevel(gLinear, uv, 0));
}

float2 rcParameters(float3 world, uint objectID)
{
    return rcParametersLocal(world - gField.clipLevels[objectID].xyz, objectID);
}
