#pragma once

struct VoxelPrototype
{
    float4 originAndPitch;
    uint4 shapeAndDepth;
    uint4 resources; // payload base, available LODs, has visibility masks, first brick node
};

struct VoxelInstance
{
    float4 worldFromLocal[3];
    float4 localFromWorld[3];
    uint4 metadata; // x is the prototype index

    float3 toLocal(float3 v, float w)
    {
        float4 p = float4(v,w);
        return float3(dot(localFromWorld[0],p),dot(localFromWorld[1],p),dot(localFromWorld[2],p));
    }
    float3 toWorld(float3 v, float w)
    {
        float4 p = float4(v,w);
        return float3(dot(worldFromLocal[0],p),dot(worldFromLocal[1],p),dot(worldFromLocal[2],p));
    }
    float3 transformNormal(float3 n)
    {
        return n.x*localFromWorld[0].xyz + n.y*localFromWorld[1].xyz + n.z*localFromWorld[2].xyz;
    }
};

struct InstanceRay
{
    float3 origin;
    float3 direction;
    float3 cameraEnd; // far-plane point for the primary segment
    bool primary;
    uint sourceInstance;
    int3 sourceMin;
    uint sourceSize;
    float3 sourceCell; // exact biased origin in the originating grid
    float radius; // world-space footprint radius at segment origin
    float inheritedWidth; // world-space cell width, zero selects cone LOD
};

struct InstanceHit
{
    uint instanceID;
    uint prototypeID;
    float t;
    InstanceRay segment;
#if USE_OCEAN_MESH
    OceanHit ocean; // Nearest boundary on this segment, retained across null events.
#endif
};

struct LocalGridQuery
{
    uint instanceID;
    uint prototypeID;
    float3 anchorCell;
    float cellsPerWorldUnit;
    float cursorT;
    uint cursorInstance;
    VoxelPayloadAddress cursorPayload;
};

StructuredBuffer<VoxelInstance> voxelInstances;
StructuredBuffer<VoxelPrototype> voxelPrototypes;
RaytracingAccelerationStructure voxelSceneAS;
StructuredBuffer<OctreeNode> prototypeOctrees[VOXEL_PROTOTYPE_COUNT];
#if USE_LEAF_BRICKS
StructuredBuffer<uint3> prototypeBricks[VOXEL_PROTOTYPE_COUNT];
#endif
