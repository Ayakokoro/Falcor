#pragma once

#if USE_SCENE_MESH
import Scene.RaytracingInline;
import Scene.Material.MaterialFactory;
import Utils.Geometry.GeometryHelpers;

static const uint kSceneMeshInstance = 0xfffffffdu;

// Retain the nearest triangle along one world-space segment. Null events
// in front of it advance only the voxel cursor.
struct SceneMeshHit
{
    float t;
    TriangleHit triangle;
};

SceneMeshHit intersectSceneMesh(RayDesc desc, bool shadow)
{
    SceneMeshHit result = {};
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
    query.TraceRayInline(gScene.rtAccel, shadow ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE, 255, desc);
    while (query.Proceed()) {}
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        result.t = query.CommittedRayT();
        result.triangle = getCommittedTriangleHit(query);
    }
    return result;
}
#endif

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
    uint4 metadata; // prototype, first payload buffer, first split size, octree node base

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
    OceanHit ocean; // Nearest water or coast triangle, retained across null events.
#elif USE_SCENE_MESH
    SceneMeshHit mesh;
#endif
};

struct LocalGridQuery
{
    uint instanceID;
    uint prototypeID;
    uint firstBuffer;
    uint firstSplitSize;
    uint nodeBase;
    float3 anchorCell;
    float cellsPerWorldUnit;
    float cursorT;
    uint cursorInstance;
    VoxelPayloadAddress cursorPayload;
#if STOCHASTIC_TRAVERSAL
    float3 view; // Match the local-space coverage direction used by shading.
#endif
};

StructuredBuffer<VoxelInstance> voxelInstances;
StructuredBuffer<VoxelPrototype> voxelPrototypes;
RaytracingAccelerationStructure voxelSceneAS;
#if SHARED_OCTREE_BUFFER
StructuredBuffer<OctreeNode> prototypeOctrees[1];
#else
StructuredBuffer<OctreeNode> prototypeOctrees[VOXEL_PROTOTYPE_COUNT];
#endif
#if USE_LEAF_BRICKS
StructuredBuffer<uint3> prototypeBricks[VOXEL_PROTOTYPE_COUNT];
#endif
