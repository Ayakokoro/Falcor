#include "Voxel/VoxelGrid.slang"
#include "Math/VoxelizationUtility.slang"
#include "VoxelizationShared.slang"
#include "MixLightSampler.slang"
#include "VoxelSelection.slang"
import Rendering.Materials.StandardMaterial;
import Utils.Sampling.UniformSampleGenerator;

// 0: original traversal, 1: per-instance acceptance, 2: ordered validation.
#ifndef STOCHASTIC_TRAVERSAL
#define STOCHASTIC_TRAVERSAL 0
#endif
#if STOCHASTIC_TRAVERSAL
import Utils.Math.HashUtils;
#endif

#ifndef MAX_BOUNCE
#define MAX_BOUNCE 3
#endif

#ifndef MAX_OCTREE_DEPTH
#define MAX_OCTREE_DEPTH 23
#endif

#ifndef RAY_MARCHING_BUFFER_COUNT
#define RAY_MARCHING_BUFFER_COUNT 1
#endif

// The loader allocates at least one split per prototype, including empty grids.
#define ONE_SPLIT_PER_PROTOTYPE (VOXEL_INSTANCED_SCENE && RAY_MARCHING_BUFFER_COUNT == VOXEL_PROTOTYPE_COUNT)

#define RAY_BIAS 1e-4f // cell-space t-offset to avoid self-intersection

StructuredBuffer<VisibleMaterialRecord> gBuffer[RAY_MARCHING_BUFFER_COUNT];
StructuredBuffer<PackedVisibleLobe> lobeBuffer[RAY_MARCHING_BUFFER_COUNT];
StructuredBuffer<uint> visibilityMaskBuffer[RAY_MARCHING_BUFFER_COUNT];
StructuredBuffer<ProjectionAreaFunc> totalProjectedAreaBuffer[RAY_MARCHING_BUFFER_COUNT];
StructuredBuffer<Ellipsoid> pBuffer[RAY_MARCHING_BUFFER_COUNT];
#if VOXEL_INSTANCED_SCENE
#if SHARED_OCTREE_BUFFER
#define READ_NODE(i) prototypeOctrees[0][job.nodeBase + (i)]
#else
#define READ_NODE(i) prototypeOctrees[NonUniformResourceIndex(job.prototypeID)][i]
#endif
#define LOCAL_BRICKS prototypeBricks[NonUniformResourceIndex(job.prototypeID)]
#else
StructuredBuffer<OctreeNode> octreeBuffer;
#define READ_NODE(i) octreeBuffer[i]
#define LOCAL_BRICKS leafBricks
#if USE_LEAF_BRICKS
// At LOD 2 each record spans two octree levels (64 leaves in Morton order).
StructuredBuffer<uint3> leafBricks;
#endif
#endif

RWStructuredBuffer<VoxelSelection> selectedVoxel;

#if !VOXEL_INSTANCED_SCENE
cbuffer GridData
{
    float3 gridMin;
    float3 voxelSize;
    uint3 voxelCount;
    uint octreeMaxDepth;
}
#endif

cbuffer CB
{
#if USE_LEAF_BRICKS
    uint firstBrickNode;
#endif
    uint2 pixelCount;
    float4x4 invVP;
    float shadowBias;
    uint drawMode;
    uint frameIndex;
    float minPdf;
    float transmittanceThreshold;
    bool renderBackGround;
    bool outputVoxelFootprint;
#if USE_OCEAN_MESH
    bool oceanEnabled;
    float oceanIor;
    float3 oceanSlope; // slope multiplier, minimum normalized Y and minimum vertex height
    float3 oceanSigmaA;
#if USE_COAST_MESH
    uint coastFirstTriangle;
    uint coastMaterialCount;
    bool terrainHeightBlend;
    float terrainBlendOffset;
#endif
#endif
    float4 clearColor;
    uint2 selectedPixel;
    bool pickEnabled;
    float tanHalfFovY;  // tan(FovY / 2), for primary ray cone
    float lodSwitchThreshold; // child voxel widths per pixel at the transition to their parent
    int forcedLOD;      // -1=disabled, 0=finest leaf, N=stop N levels above leaf
    int maxLODLevel;    // cap dynamic LOD stop: -1=no cap, N=never stop coarser than N levels above leaf
    uint availableLODLevels; // generated parent levels; 0 means leaf data only
    uint reflectionLodMode; // 0: inherit hit LOD, 1: material ray cone
    float materialSpreadScale;
    uint gbSplits[RAY_MARCHING_BUFFER_COUNT]; // exclusive global end index per buffer
    float coverageBlend; // 0=raw coverage, 1=fill all empty cavity
    uint internalVisibilityMode;
    bool visibilityMasksAvailable;
    uint maxTransmission;
#if USE_TRANSMISSION_ROULETTE
    uint transmissionRouletteStart;
    float transmissionRouletteSurvival;
#endif
    float3 maskIncidentDirection;
    uint maskLobe;
}

#include "VoxelPayloadAddress.slang"
#if VOXEL_INSTANCED_SCENE
#if USE_OCEAN_MESH
#include "Ocean.slang"
#endif
#include "VoxelInstanceResources.slang"
#endif

// Ray cone: represents the angular footprint of a ray
// Half-angle tangent grows with BSDF roughness at each bounce
struct RayCone
{
    float tanHalfAngle; // tan(θ/2), where θ is the cone's full opening angle
    float bias;         // footprint radius at ray origin (cell-space), inherited from previous bounces
};

// A parent of width N replaces children of width N/2 when the pixel
// diameter 2*r exceeds threshold*N/2. At sqrt(2) this rounds log2(2*r)
// to the nearest level, with ties staying finer. Preserve the shading cone.
RayCone primaryLodCone(RayCone cone)
{
    float scale = 4.f / lodSwitchThreshold;
    cone.tanHalfAngle *= scale;
    cone.bias *= scale;
    return cone;
}

struct HitResult
{
    bool hit;
    int3 cellInt;    // in LOD-0 coordinate space
    float3 cell;     // in LOD-0 coordinate space
    VoxelPayloadAddress payload;
    uint nodeSize;   // size in LOD-0 cells of the node where hit occurred (1=leaf, >1=LOD stop)
    float lodLevel;  // continuous LOD = log2(footprint), clamped to ≥0; 0=leaf
    int3 nodeMinCell; // Actual traversed node, independent of rounding at its exit face.
    uint transmissionParent; // Mid-tree ancestor of this hit. Zero selects the root.
#if VOXEL_INSTANCED_SCENE
    InstanceHit placement;
#endif
};

#if VOXEL_INSTANCED_SCENE
#define INITIAL_PLACEMENT , (InstanceHit)0
#else
#define INITIAL_PLACEMENT
#endif

#if STOCHASTIC_TRAVERSAL
// Per-invocation state. DXR can enumerate candidates in any order, including
// instances behind the eventual winner. No candidate advances the path RNG.
static uint segmentSeed;
static uint rejectionBound;
static bool orderedTraversal;

bool acceptVoxel(HitResult hit, uint instanceID, float coverage)
{
    if (coverage >= 1.f) return true;
    // Distinct spatial nodes may share a material record. Use the node's
    // coordinates and level, independent of resident buffer packing.
    uint3 cell = uint3(hit.nodeMinCell);
    uint seed = jenkinsHash(segmentSeed ^ instanceID);
    uint node = cell.x * 0x8da6b343u ^ cell.y * 0xd8163841u ^ cell.z * 0xcb1ab31fu;
    uint bits = jenkinsHash(seed ^ node ^ (hit.nodeSize * 0x9e3779b9u));
    return (bits >> 8) * 0x1p-24 < coverage;
}
#endif

struct PsOut
{
    float4 color : SV_Target0;
};

bool outsideGrid(int3 cellInt, uint3 extent)
{
    return any(cellInt < int3(0)) || any(cellInt >= (int3)extent);
}

VisibleMaterialRecord loadGBuffer(VoxelPayloadAddress address)
{
    return gBuffer[NonUniformResourceIndex(address.bufferIndex)][address.localIndex];
}

Ellipsoid loadPBuffer(VoxelPayloadAddress address)
{
    return pBuffer[NonUniformResourceIndex(address.bufferIndex)][address.localIndex];
}

VisibilityMaskPair loadVisibilityMaskPair(VoxelPayloadAddress address, float3 l, float3 v)
{
    uint first = address.localIndex * kVisibilityMaskWordsPerRecord;
    return loadVisibilityMaskPair(visibilityMaskBuffer[NonUniformResourceIndex(address.bufferIndex)], first, l, v);
}

float3 localDirection(HitResult hit, float3 direction)
{
#if VOXEL_INSTANCED_SCENE
    return normalize(voxelInstances[hit.placement.instanceID].toLocal(direction, 0));
#else
    return direction;
#endif
}

bool hasVisibilityMasks(HitResult hit)
{
#if VOXEL_INSTANCED_SCENE
    return voxelPrototypes[hit.placement.prototypeID].resources.z != 0;
#else
    return visibilityMasksAvailable;
#endif
}

float areaVisibility(HitResult hit, float3 l)
{
    VoxelPayloadAddress addr = hit.payload;
    ProjectionAreaFunc total = totalProjectedAreaBuffer[NonUniformResourceIndex(addr.bufferIndex)][addr.localIndex];
    return projectedAreaVisibility(loadGBuffer(addr).polygonsProjAreaFunc, total, localDirection(hit, l));
}

float3 evalVisibleSurface(RayMarchingSurface surface, HitResult hit, float3 l, float3 v, float3 h)
{
#if USE_COAST_MESH
    if (hit.placement.instanceID == kCoastInstance)
    {
        // The mesh has no voxel payload, internal visibility mask or GGX lobe.
        CoastPoint pt = coastPoint(hit.placement.ocean, v);
        return dot(pt.ng, l) > 0.f ? surface.lobes[0].frostBite.diffuse * (max(dot(pt.ns, l), 0.f) / Pi) : 0.f;
    }
#elif USE_SCENE_MESH
    if (hit.placement.instanceID == kSceneMeshInstance)
    {
        TriangleHit tri = hit.placement.mesh.triangle;
        float3 ng = gScene.getFaceNormalW(tri.instanceID, tri.primitiveIndex);
        // A normal map must not reflect light across the geometric surface.
        return dot(ng, l) * dot(ng, v) > 0.f ? surface.eval(l, v, h) : 0.f;
    }
#endif
    VisibilityMaskPair pair = {};
#if CHECK_VISIBILITY
    if (internalVisibilityMode == 3)
        return surface.eval(l, v, h) * areaVisibility(hit, l);
    if (internalVisibilityMode == 1 && hasVisibilityMasks(hit))
        pair = loadVisibilityMaskPair(hit.payload, localDirection(hit,l), localDirection(hit,v));
#endif
    return evalRayMarchingSurface(surface, l, v, h, true,
        internalVisibilityMode, hasVisibilityMasks(hit), pair);
}

float reflectedConeSlope(float incomingSlope, VoxelScatterSample scatter, uint previousReflections)
{
    const float maxHalfAngle = Pi * 0.25f;
    if (materialSpreadScale == 0.0f) return incomingSlope;
    float baseHalfAngle = maxHalfAngle; // Diffuse reflection
    if (scatter.kind == VoxelScatterKind::GGX)
    {
        // GGX tangent-plane variance (Akenine-Moller et al., JCGT 2021, section 4).
        // sigma is the later-bounce full-angle increment. Bound the half-angle
        // before applying the multiplier so rough materials remain adjustable.
        float alpha = scatter.roughness * scatter.roughness;
        float alpha2 = alpha * alpha;
        float variance = 0.5f * alpha2 / max(1.0f - alpha2, 1e-4f);
        baseHalfAngle = min(0.5f * sqrt(variance), maxHalfAngle);
    }
    float depthScale = previousReflections == 0 ? 0.25f : 1.0f;
    return tan(min(maxHalfAngle, atan(incomingSlope) + materialSpreadScale * depthScale * baseHalfAngle));
}

HitResult rayHitTE(Ellipsoid ellipsoid, float3 cell, float3 direction, int3 cellInt, VoxelPayloadAddress address, uint nodeSize)
{
    // Compute node-local coordinates for ellipsoid intersection.
    // Ellipsoid is defined in node-local [0,1]³ space (fitted over the entire node),
    // but the incoming coordinates are in LOD-0 cell space.
    // Convert to node-local space, intersect, then convert back to LOD-0.
    // In-grid indices are nonnegative and every node side is a power of two.
    int3 nodeMinCell = cellInt & -int(nodeSize);
    float3 localOrigin = (cell - float3(nodeMinCell)) / float(nodeSize);
    // Direction in node-local space: a step of 1 LOD-0 cell = step of 1/nodeSize in node-local
    float3 nodeDir = direction / float(nodeSize);

    int3 dirs = int3(sign(nodeDir));
    float3 border = (dirs + 1) / 2;
    float3 t = (border - localOrigin) / select(nodeDir != 0.0f, nodeDir, 1.0f);
    // t is in LOD-0 units; max distance to exit a node is ≤ √3 * nodeSize
    float tMin = 2.0f * float(nodeSize);
    if (nodeDir.x != 0 && t.x < tMin) tMin = t.x;
    if (nodeDir.y != 0 && t.y < tMin) tMin = t.y;
    if (nodeDir.z != 0 && t.z < tMin) tMin = t.z;
    float3 to = localOrigin + tMin * nodeDir;

    float2 inOut = ellipsoid.clip(localOrigin, to);

    // Convert intersection back to LOD-0 cell space
    float3 hitLocal = localOrigin + inOut.x * (to - localOrigin);
    float3 hitCell = float3(nodeMinCell) + hitLocal * float(nodeSize);
    int3 hitCellInt = int3(floor(hitCell));

    HitResult result = { inOut.x >= 0, hitCellInt, hitCell, address, nodeSize, 0.0f, nodeMinCell, 0 INITIAL_PLACEMENT };
    return result;
}

HitResult rayHitVoxel(float3 cell, float3 direction, int3 cellInt, VoxelPayloadAddress address, uint nodeSize)
{
#if !CHECK_ELLIPSOID
    return { true, cellInt, cellInt + 0.5f, address, nodeSize, 0.0f, cellInt & -int(nodeSize), 0 INITIAL_PLACEMENT };
#else
    Ellipsoid ellipsoid = loadPBuffer(address);
    HitResult hit = rayHitTE(ellipsoid, cell, direction, cellInt, address, nodeSize);
    if (hit.hit)
        return hit;
#endif
    return { false, cellInt, cellInt + 0.5f, (VoxelPayloadAddress)0, nodeSize, 0.0f, int3(0), 0 INITIAL_PLACEMENT };
}

// --- Parametric octree traversal (negative direction DDA) ---
// Follows the Revelles 2000 parametric approach: axes are mirrored so that
// the ray always travels in the negative direction (d < 0 everywhere).
// Coordinate space: normalized to [1,2]³.
// S_MAX is the number of mantissa bits used by the DDA, independent of tree depth.
#define S_MAX 23
#define EPSILON exp2(-float(S_MAX))

uint enterOctant(inout float3 pos, float size, float3 centerTimes, float entry)
{
    uint idx = 0;
    if (centerTimes.x > entry) { idx |= 1; pos.x += size; }
    if (centerTimes.y > entry) { idx |= 2; pos.y += size; }
    if (centerTimes.z > entry) { idx |= 4; pos.z += size; }
    return idx;
}



enum class OctreeQuery { FirstHit, Coverage, Shadow };

// Parametric octree traversal using Revelles 2000 negative-direction DDA.
// Merges the speed of parametric space stepping with LOD control (forced/dynamic),
// ellipsoid intersection tests, and ignoreNodeSize pre-skip from the original
// parameterized stack-based traversal.
// from: starting point in LOD-0 cell space
HitResult traceOctree(
#if VOXEL_INSTANCED_SCENE
                      LocalGridQuery job,
#endif
                      float3 from, float3 direction, float maxDistance, uint ignoreNodeSize, RayCone cone, float initialDistance, int fixedLod,
                      OctreeQuery query, out float coverage, float shadowSample = 0.0f,
                      uint transmissionParent = 0, int3 previousNodeMin = int3(0), bool straightThrough = false)
{
#if VOXEL_INSTANCED_SCENE
    VoxelPrototype asset = voxelPrototypes[job.prototypeID];
    uint3 voxelCount = asset.shapeAndDepth.xyz;
    uint octreeMaxDepth = asset.shapeAndDepth.w;
    uint availableLevels = asset.resources.y;
    uint payloadBase = asset.resources.x;
    uint firstBrick = asset.resources.w;
#else
    uint availableLevels = availableLODLevels;
    uint payloadBase = 0;
#if USE_LEAF_BRICKS
    uint firstBrick = firstBrickNode;
#endif
#endif
#if ONE_SPLIT_PER_PROTOTYPE
    const uint firstBuffer = job.prototypeID;
#elif VOXEL_INSTANCED_SCENE
    const uint firstBuffer = job.firstBuffer;
#else
    const uint firstBuffer = 0;
#endif
#if RAY_MARCHING_BUFFER_COUNT > 1 && !ONE_SPLIT_PER_PROTOTYPE
#if VOXEL_INSTANCED_SCENE
    const uint firstSplitSize = job.firstSplitSize;
#else
    const uint firstSplitSize = gbSplits[0];
#endif
#endif
    coverage = 0.0f;
    HitResult firstHit = {};
    if (octreeMaxDepth == 0) return firstHit;
    const bool adaptiveReflection = fixedLod < 0 && ignoreNodeSize > 0;
    // A manual selection, including LOD 0, takes precedence over automatic
    // traversal. Each prototype can have its own smaller set of valid levels.
    if (forcedLOD >= 0) fixedLod = min(forcedLOD, int(availableLevels));
    direction = normalizeSafe(direction);
    if (all(direction == float3(0)))
        return firstHit;

    // ===== Phase 1: ignoreNodeSize pre-skip (unchanged logic) =====
    float3 rayOrigin = from;

    if (ignoreNodeSize > 0)
    {
        float3 cell = from;
        int3 cellInt = int3(floor(from));
        int3 dirs = int3(sign(direction));
        // Parallel axes are excluded from the exit test; keep their intermediate values finite.
        float3 reciprocal = 1.0f / select(direction != 0.0f, direction, 1.0f);

        if (ignoreNodeSize == 1 && !adaptiveReflection)
        {
            leave(cell, cellInt, dirs, direction, reciprocal);
        }
        else
        {
            float3 cellFloat = cell;
            int3 blockMin;
            blockMin.x = int(floor(cellFloat.x / float(ignoreNodeSize))) * int(ignoreNodeSize);
            blockMin.y = int(floor(cellFloat.y / float(ignoreNodeSize))) * int(ignoreNodeSize);
            blockMin.z = int(floor(cellFloat.z / float(ignoreNodeSize))) * int(ignoreNodeSize);
            // The hit position may round onto a neighboring cell at a face.
            if (adaptiveReflection) blockMin = previousNodeMin;

            int3 exitFace;
            exitFace.x = dirs.x > 0 ? blockMin.x + int(ignoreNodeSize) : blockMin.x;
            exitFace.y = dirs.y > 0 ? blockMin.y + int(ignoreNodeSize) : blockMin.y;
            exitFace.z = dirs.z > 0 ? blockMin.z + int(ignoreNodeSize) : blockMin.z;

            float3 tToExit = (float3(exitFace) - cell) * reciprocal;
            float tMin = 2.0f * float(ignoreNodeSize);
            if (direction.x != 0 && tToExit.x < tMin) tMin = tToExit.x;
            if (direction.y != 0 && tToExit.y < tMin) tMin = tToExit.y;
            if (direction.z != 0 && tToExit.z < tMin) tMin = tToExit.z;
            if (tMin < 0) tMin = 0;

            cell += tMin * direction;
            cellInt = int3(floor(cell + direction * RAY_BIAS));
        }

        rayOrigin = cell + direction * RAY_BIAS;
        if (adaptiveReflection && outsideGrid(int3(floor(rayOrigin)),voxelCount)) return firstHit;
    }

    // ===== Phase 2: normalize + mirror for negative-direction traversal =====
    uint rootSize = 1u << octreeMaxDepth;

    // Normalize ray origin to [1,2]³ space
    float3 p = rayOrigin / float(rootSize) + 1.0f;
    p = clamp(p, 1.0f, 2.0f);

    float3 d = direction;
    if (abs(d.x) < EPSILON) d.x = d.x < 0.0f ? -EPSILON : EPSILON;
    if (abs(d.y) < EPSILON) d.y = d.y < 0.0f ? -EPSILON : EPSILON;
    if (abs(d.z) < EPSILON) d.z = d.z < 0.0f ? -EPSILON : EPSILON;

    precise float3 coef = -1.0f / abs(d);
    precise float3 bias = coef * p;

    // octant_mask: bit i = 1 means axis i WAS mirrored (original d[i] > 0).
    // Starts at 0; XOR toggles bits for axes whose original direction was positive.
    uint octant_mask = 0;
    if (d.x > 0.0f) { octant_mask ^= 1; bias.x = 3.0f * coef.x - bias.x; }
    if (d.y > 0.0f) { octant_mask ^= 2; bias.y = 3.0f * coef.y - bias.y; }
    if (d.z > 0.0f) { octant_mask ^= 4; bias.z = 3.0f * coef.z - bias.z; }

    int3 mirroredSourceCell = select(d > 0, int(rootSize) - 1 - previousNodeMin, previousNodeMin);
    float skippedDistance = dot(rayOrigin - from, direction);

    // ===== Phase 3: root entry / exit in parametric space =====
    precise float t_min = max(max(2.0f * coef.x - bias.x, 2.0f * coef.y - bias.y), 2.0f * coef.z - bias.z);
    precise float t_max = min(min(1.0f * coef.x - bias.x, 1.0f * coef.y - bias.y), 1.0f * coef.z - bias.z);

    float h = t_max;
    t_min = max(t_min, 0.0f);

    // A finite light's distance starts at 'from', before skipping the source node.
    if (maxDistance > 0)
        t_max = min(t_max, (maxDistance - skippedDistance) / float(rootSize));

    if (t_min > t_max)
        return firstHit;

    precise float t_entry = t_min;
#if VOXEL_INSTANCED_SCENE
    if (job.cursorT >= 0 && fixedLod >= 0 && forcedLOD <= 0)
    {
        // Preserve the original ray and its DDA coefficients. Any node entered
        // farther than its maximum diagonal before the cursor has an older hit.
        float width = float(1u << availableLevels);
        float distanceToOrigin = dot(rayOrigin-job.anchorCell,direction);
        float safeEntry = (job.cursorT*job.cellsPerWorldUnit-distanceToOrigin-2.0f*width)/float(rootSize);
        t_min = max(t_min,safeEntry);
        if (t_min > t_max) return firstHit;
    }
#endif
    // ===== Phase 4: initialize state machine =====
    // The root is depth 0. At depth d we inspect a child and save its parent
    // in slot d-1 only when descending further. A 1024^3 grid has D=10,
    // uses slots 0..8, and reserves 10 for the deepest tree in that scene.
    uint3 stack[MAX_OCTREE_DEPTH];
    precise float3 pos = float3(1.0f, 1.0f, 1.0f);
    int scale = S_MAX - 1;
    precise float scale_exp2 = 0.5f;
    precise float3 rootCenterTimes = 1.5f * coef - bias;
    precise float3 centerTimes = rootCenterTimes;
    const float rootExit = t_max;
    // Keep one ancestor per hit. Rebuilding the DDA from the biased hit position
    // also works when rounding or the cell-center approximation moves the ray.
    const uint subtreeLod = octreeMaxDepth / 2u;
    const int subtreeScale = S_MAX - int(octreeMaxDepth - subtreeLod);
    uint hitParent = 0;
    uint exhaustedParent = 0;
    bool insideCachedParent = false;
    if (transmissionParent != 0 && fixedLod >= 0 && fixedLod < int(subtreeLod) && forcedLOD < int(subtreeLod))
    {
        int side = 1 << subtreeLod;
        int3 blockMin = previousNodeMin & ~(side - 1);
        float3 lower = 1.0f + float3(blockMin) / float(rootSize);
        float extent = float(side) / float(rootSize);
        // Mirroring and the multiply/subtract split tests round differently.
        // Near a face, let the root walk decide which subtree owns the origin.
        const float faceMargin = 8.0f * EPSILON;
        if (all(p > lower + faceMargin) && all(p < lower + extent - faceMargin))
        {
            insideCachedParent = true;
            hitParent = transmissionParent;
            scale = subtreeScale - 1;
            scale_exp2 = extent * 0.5f;
            pos = float3(d.x > 0 ? 3.0f - lower.x - extent : lower.x,
                         d.y > 0 ? 3.0f - lower.y - extent : lower.y,
                         d.z > 0 ? 3.0f - lower.z - extent : lower.z);
            precise float3 cornerTimes = pos * coef - bias;
            centerTimes = scale_exp2 * coef + cornerTimes;
            t_max = min(t_max, min(min(cornerTimes.x, cornerTimes.y), cornerTimes.z));
            h = t_max;
        }
    }
    uint idx = enterOctant(pos, scale_exp2, centerTimes, t_min);
#if USE_LEAF_BRICKS
    // Coarse and dynamic hits still need the independently fitted LOD 1/2 ellipsoids.
    bool useLeafBricks = straightThrough && fixedLod == 0 && forcedLOD <= 0 && subtreeLod >= 2 && firstBrick != 0xffffffffu;
    uint3 brick = uint3(0);
    if (useLeafBricks && insideCachedParent && subtreeLod == 2)
        brick = LOCAL_BRICKS[hitParent - firstBrick];
#endif

    // ===== Phase 5: main traversal loop (INTERSECT → PUSH | ADVANCE → POP) =====
    // At level d a line crosses at most 3 * 2^d cells. Summing all
    // levels bounds the full coverage walk, including internal nodes.
    OctreeNode parent = READ_NODE(hitParent);
#if STOCHASTIC_TRAVERSAL
    // Ordered replays can revisit every rejected event before the next hit.
    uint maxIter = rootSize * 6u + 64u;
#else
    uint maxIter = rootSize * (query == OctreeQuery::FirstHit ? 3u : 6u) + 64u;
#endif
    uint iter = 0;

    while (scale < S_MAX)
    {
        if (++iter > maxIter || t_min > rootExit) break;

        precise float3 t_corner = pos * coef - bias;
        precise float tc_max = min(min(t_corner.x, t_corner.y), t_corner.z);

        uint child_shift = idx ^ octant_mask;   // un-mirror child index → real memory layout
        uint octreeDepth = S_MAX - scale;
        uint nodeLOD = octreeMaxDepth - octreeDepth;
        uint childgbIdx = 0;
        OctreeNode childNode = {};
        bool childExists;
#if USE_LEAF_BRICKS
        if (useLeafBricks && nodeLOD < 2)
        {
            // At LOD 1 the octant selects a byte. The LOD 0 parent stored on
            // descent is that byte's octant, so no bottom-level node fetch is needed.
            uint group = nodeLOD == 1 ? child_shift : parent.childBase;
            uint word = group < 4 ? brick.x : brick.y;
            uint shift = (group & 3u) * 8u;
            if (nodeLOD == 1)
            {
                childNode.childMask = (word >> shift) & 255u;
                childExists = childNode.childMask != 0;
                childNode.childBase = group; // Synthetic parent for the last descent.
            }
            else
            {
                uint bit = 1u << (shift + child_shift);
                childExists = (word & bit) != 0;
                childNode.dataIndex = brick.z + countbits(word & (bit - 1u))
                                    + (group < 4 ? 0u : countbits(brick.x));
            }
        }
        else
#endif
        {
            childExists = (parent.childMask & (1u << child_shift)) != 0;
            if (childExists && t_min <= t_max)
            {
                childgbIdx = parent.childBase + countbits(parent.childMask & ((1u << child_shift) - 1));
                childNode = READ_NODE(childgbIdx);
            }
        }

        // --- INTERSECT ---
        if (childExists && t_min <= t_max)
        {
            bool isLeaf = (childNode.childMask == 0);

            precise float tv_max = min(t_max, tc_max);
            precise float half_scale = scale_exp2 * 0.5f;

            // --- Node metadata for LOD decisions ---
            uint nodeSize    = 1u << nodeLOD;                    // 1 at leaf

            bool atFixedLevel = (int)nodeLOD == fixedLod;

            float worldDist = (tc_max - t_entry) * float(rootSize);
            bool containsSource = false;
            if (adaptiveReflection)
            {
                // Evaluate reflected footprints at node entry, measured from the
                // actual scattering point, including the skip out of its node.
                worldDist = skippedDistance + t_min * float(rootSize);
                int3 mirroredNodeMin = int3((pos - 1.0f) * float(rootSize));
                containsSource = nodeSize >= ignoreNodeSize &&
                    all((mirroredSourceCell & -int(nodeSize)) == mirroredNodeMin);
                // Descend through source ancestors even when a coarse LOD is
                // forced; siblings can use the first eligible level below it.
                atFixedLevel = forcedLOD >= 0 && (int)nodeLOD <= fixedLod;
            }
            float footprint = cone.bias + max(worldDist, 0.0f) * cone.tanHalfAngle;
            bool lodLevelOK  = (maxLODLevel < 0) || ((int)nodeLOD <= maxLODLevel);
            bool dynamicStop = (fixedLod < 0) && lodLevelOK &&
                               (footprint > (float)nodeSize);

            // Straight-through rays use a fixed LOD. Intermediate structural
            // nodes can be traversed without fetching their material record.
            bool shouldStop = false;
            VoxelPayloadAddress address = { firstBuffer, childNode.dataIndex };
            if (!containsSource && (isLeaf || atFixedLevel || dynamicStop) && nodeLOD <= availableLevels)
            {
#if RAY_MARCHING_BUFFER_COUNT > 1 && !ONE_SPLIT_PER_PROTOTYPE
                if (address.localIndex >= firstSplitSize)
                    address = resolveGlobalPayload(payloadBase + childNode.dataIndex);
#endif
                shouldStop = loadGBuffer(address).area > 0.0f;
            }
            bool forcedStop = (atFixedLevel && shouldStop) || (containsSource && nodeSize == ignoreNodeSize);

            // --- Hit test when a stopping condition is met ---
            if (shouldStop && t_min <= tv_max)
            {
                float3 temp = pos;
                if ((octant_mask & 1) == 1) temp.x = 3.0f - scale_exp2 - pos.x;
                if ((octant_mask & 2) == 2) temp.y = 3.0f - scale_exp2 - pos.y;
                if ((octant_mask & 4) == 4) temp.z = 3.0f - scale_exp2 - pos.z;

                precise float3 hit_pos = min(max(p + t_min * d, temp + EPSILON), temp + scale_exp2 - EPSILON);

                precise float3 localHit = hit_pos - 1.0f;

                // in LOD-0 cell space, the hit point is:
                precise float3 hitCell  = localHit * rootSize;
                // in LOD-0 cell space, the hit cell is:
                int3 cellInt = int3(floor(hitCell));

                if (!outsideGrid(cellInt,voxelCount))
                {
                    HitResult hit = rayHitVoxel(hitCell, direction, cellInt, address, nodeSize);
#if VOXEL_INSTANCED_SCENE
                    if (hit.hit)
                    {
                        // Derive this event from the original ray segment on every restart. Clipping
                        // an overlapping ellipsoid at the previous hit would manufacture another hit.
                        float t = dot(hit.cell-job.anchorCell,direction) / job.cellsPerWorldUnit;
                        hit.placement.t = max(0.0f,t);
                        bool consumed = t < job.cursorT || (hit.placement.t == job.cursorT &&
                            (job.instanceID < job.cursorInstance ||
                             (job.instanceID == job.cursorInstance && address.atOrBefore(job.cursorPayload))));
                        if (consumed)
                        {
                            fixedLod = int(nodeLOD);
                            hit.hit = false;
                            forcedStop = true;
                        }
                    }
#endif
                    if (hit.hit)
                    {
#if CHECK_ELLIPSOID
                        // The last node can straddle a finite light's endpoint. Its ellipsoid can lie beyond it.
                        if (maxDistance > 0 && dot(hit.cell - from, direction) > maxDistance) return firstHit;
#endif
                        hit.lodLevel = log2(max(footprint, 1.0f));
                        if (nodeLOD < subtreeLod) hit.transmissionParent = hitParent;
                        if (query == OctreeQuery::FirstHit)
                        {
#if STOCHASTIC_TRAVERSAL
                            if (orderedTraversal) return hit;
                            float c = loadGBuffer(address).thresholdedCoverage(job.view, transmittanceThreshold, coverageBlend);
                            if (acceptVoxel(hit, job.instanceID, c)) return hit;

                            // Follow the same cursor and inherited LOD as an ordered
                            // restart, but keep this DDA and its ancestor stack live.
                            job.cursorT = hit.placement.t;
                            job.cursorInstance = job.instanceID;
                            job.cursorPayload = address;
                            if (++rejectionBound > maxTransmission) return firstHit;
#else
                            return hit;
#endif
                        }
                        else if (query == OctreeQuery::Shadow)
                        {
                            float c = loadGBuffer(address).thresholdedCoverage(-direction, transmittanceThreshold, coverageBlend);
                            coverage += (1.0f - coverage) * c;
                            // One uniform threshold samples the first blocker along the whole connection.
                            if (shadowSample < coverage) return hit;
                        }
                        else
                        {
                            if (!firstHit.hit) firstHit = hit;
                            float c = loadGBuffer(address).calcCoverage(-direction, coverageBlend);
                            coverage += (1.0f - coverage) * c;
                            if (coverage >= 1.0f) return firstHit;
                        }

                        // Continue along the same ray at the inherited LOD.
                        // This node already contributed, so advance past its children.
                        fixedLod = int(nodeLOD);
                        forcedStop = true;
                    }
                }
            }

            // --- PUSH: descend into child ---
            // Unavailable internal nodes also come through this path because
            // forcedStop requires a valid material. Dynamic-stop nodes that miss
            // the ellipsoid likewise continue descending.
            bool wantPush = nodeLOD > 0 && !isLeaf && !forcedStop && (t_min <= tv_max)
                         && (exhaustedParent == 0 || nodeLOD != subtreeLod || childgbIdx != exhaustedParent);

#if USE_LEAF_BRICKS
            if (wantPush && useLeafBricks && nodeLOD == 2)
            {
                brick = LOCAL_BRICKS[childgbIdx - firstBrick];
            }
#endif
            if (wantPush)
            {
                if (tc_max < h)
                {
                    // Restore both child links on POP without fetching the parent again.
                    stack[octreeDepth - 1] = uint3(parent.childBase, parent.childMask, asuint(t_max));
                }

                h = tc_max;

                parent = childNode;
                if (nodeLOD == subtreeLod) hitParent = childgbIdx;
                scale--;
                scale_exp2 = half_scale;

                // Determine which sub-octant of the child the ray enters first.
                // t_center is the parametric t at the child-cell center.
                precise float3 t_center = half_scale * coef + t_corner;
                idx = enterOctant(pos, scale_exp2, t_center, t_min);

                t_max = tv_max;
                continue;
            }
        }

        // --- ADVANCE: step to next sibling cell along the ray ---
        uint step_mask = 0;
        if (t_corner.x <= tc_max) { step_mask ^= 1; pos.x -= scale_exp2; }
        if (t_corner.y <= tc_max) { step_mask ^= 2; pos.y -= scale_exp2; }
        if (t_corner.z <= tc_max) { step_mask ^= 4; pos.z -= scale_exp2; }

        t_min = tc_max;
        idx ^= step_mask;

        // --- POP: crossed a parent boundary → return to ancestor level ---
        if ((idx & step_mask) != 0)
        {
            uint differing_bits = 0;
            if ((step_mask & 1) != 0) differing_bits |= asuint(pos.x) ^ asuint(pos.x + scale_exp2);
            if ((step_mask & 2) != 0) differing_bits |= asuint(pos.y) ^ asuint(pos.y + scale_exp2);
            if ((step_mask & 4) != 0) differing_bits |= asuint(pos.z) ^ asuint(pos.z + scale_exp2);

            scale = firstbithigh(differing_bits);
            uint slot = uint(S_MAX - 1 - scale);
            if (slot >= MAX_OCTREE_DEPTH) break; // Includes leaving the root and firstbithigh(0).
            if (insideCachedParent && scale >= subtreeScale)
            {
                // Reconstruct missing outer stack entries with the same split and
                // edge/corner tie decisions as a root walk. Skip the tested subtree.
                insideCachedParent = false;
                exhaustedParent = transmissionParent;
                hitParent = 0;
                parent = READ_NODE(0);
                scale = S_MAX - 1;
                scale_exp2 = 0.5f;
                pos = float3(1.0f);
                t_min = t_entry;
                idx = enterOctant(pos, scale_exp2, rootCenterTimes, t_min);
                h = t_max = rootExit;
                iter = 0;
                continue;
            }
            scale_exp2 = asfloat((scale - S_MAX + 127) << 23);

            uint3 stackEntry = stack[slot];
            parent.childBase = stackEntry.x;
            parent.childMask = stackEntry.y;
            t_max = asfloat(stackEntry.z);

            uint shx = asuint(pos.x) >> scale;
            uint shy = asuint(pos.y) >> scale;
            uint shz = asuint(pos.z) >> scale;

            pos.x = asfloat(shx << scale);
            pos.y = asfloat(shy << scale);
            pos.z = asfloat(shz << scale);

            idx = (shx & 1) | ((shy & 1) << 1) | ((shz & 1) << 2);
            h = 0.0f;
        }
    }

    return firstHit;
}

#if VOXEL_INSTANCED_SCENE
#include "VoxelInstanceTraversal.slang"
#else
HitResult rayMarching(float3 from, float3 direction, float maxDistance, uint ignoreNodeSize, RayCone cone, float initialDistance, int fixedLod,
                      uint transmissionParent = 0, int3 previousNodeMin = int3(0), bool straightThrough = false)
{
    float unusedCoverage;
    return traceOctree(from, direction, maxDistance, ignoreNodeSize, cone, initialDistance, fixedLod, OctreeQuery::FirstHit,
                       unusedCoverage, 0.0f, transmissionParent, previousNodeMin, straightThrough);
}

HitResult traceNextSurface(HitResult hit, float3 direction, RayCone cone, bool straightThrough, bool submerged)
{
    int lod = !straightThrough && reflectionLodMode == 1u ? -1 : (int)firstbithigh(hit.nodeSize);
    return rayMarching(hit.cell, direction, -1, hit.nodeSize, cone, 0, lod,
                       straightThrough ? hit.transmissionParent : 0, hit.nodeMinCell, straightThrough);
}

float calcLightVisibility(HitResult hit, float3 direction, float3 mainNormal, float distance, RayCone cone,
                          inout UniformSampleGenerator shadowSg, bool lit = true)
{
    float ignoreDistance = 2;
    distance /= voxelSize.x;
    if (distance >= 0 && distance <= ignoreDistance)
        return 1;
    float3 from = hit.cell + shadowBias * mainNormal;
    float maxDistance = distance - ignoreDistance;
    if (distance >= 0)
    {
        maxDistance -= dot(from - hit.cell, direction);
        if (maxDistance <= 0) return 1;
    }
    int lod = (int)firstbithigh(hit.nodeSize);
#if CHECK_COVERAGE
    float sample = sampleNext1D(shadowSg);
#endif
    // Keep the shadow RNG aligned for later bounces, even for a dark surface.
    if (!lit) return 0.f;
#if CHECK_COVERAGE
    float coverage;
    HitResult blocker = traceOctree(from, direction, maxDistance, hit.nodeSize, cone, 0, lod,
                                    OctreeQuery::Shadow, coverage, sample);
#else
    HitResult blocker = rayMarching(from, direction, maxDistance, hit.nodeSize, cone, 0, lod);
#endif
    return blocker.hit ? 0 : 1;
}
#endif

float3 worldHitPoint(HitResult hit)
{
#if VOXEL_INSTANCED_SCENE
#if USE_COAST_MESH
    if (hit.placement.instanceID == kCoastInstance)
        return coastPoint(hit.placement.ocean, -hit.placement.segment.direction).p;
#elif USE_SCENE_MESH
    if (hit.placement.instanceID == kSceneMeshInstance)
        return gScene.getVertexData(hit.placement.mesh.triangle).posW;
#endif
#if USE_OCEAN_MESH
    if (hit.placement.instanceID == kOceanInstance)
        return hit.placement.segment.origin + hit.placement.t * hit.placement.segment.direction;
#endif
    VoxelPrototype asset = voxelPrototypes[hit.placement.prototypeID];
    return voxelInstances[hit.placement.instanceID].toWorld(asset.originAndPitch.xyz + asset.originAndPitch.w*hit.cell,1);
#else
    return gridMin + hit.cell * voxelSize;
#endif
}

#if USE_SCENE_MESH
RayMarchingSurface sceneMeshSurface(InstanceHit hit, float coneSlope)
{
    TriangleHit tri = hit.mesh.triangle;
    float3 view = -hit.segment.direction;
    VertexData vertex = gScene.getVertexDataRayCones(tri.instanceID, tri.primitiveIndex, tri.getBarycentricWeights());
    uint materialID = gScene.getMaterialID(tri.instanceID);
    ShadingData sd = gScene.materials.prepareShadingData(vertex, materialID, view);
    // Use the physical cone diameter, independent of the voxel LOD multiplier.
    float width = 2.f * (hit.segment.radius + hit.t * coneSlope);
    float cosine = max(abs(dot(vertex.faceNormalW, view)), 1e-5f);
    float lod = vertex.coneTexLODValue + log2(max(width, 1e-8f) / cosine);
    StandardMaterial material;
    material.header = sd.mtl;
    material.data = gScene.materials.getBasicMaterialData(materialID);
    StandardMaterialInstance source = material.setupMaterialInstance(
        gScene.materials, sd, ExplicitRayConesLodTextureSampler(lod), 0);
    VisibleLobeBRDF brdf = {};
    brdf.n = source.sf.N;
    if (dot(brdf.n, view) < 0.f) brdf.n = -brdf.n;
    buildTBN(brdf.t, brdf.b, brdf.n);
    float roughness = max(float(source.data.roughness), MinRough);
    brdf.frostBite.init(source.data.diffuse, roughness);
    brdf.cookTorrence.init(source.data.specular, roughness);
    brdf.specularWeight = brdf.evalSpecularWeight();
    RayMarchingSurface surface = {};
    surface.lobeCount = 1;
    surface.weights[0] = 1.f;
    surface.lobes[0] = brdf;
    return surface;
}
#endif

RayMarchingSurface hitSurface(HitResult hit, VisibleMaterialRecord material, float coneSlope = 0.f)
{
#if USE_COAST_MESH
    if (hit.placement.instanceID == kCoastInstance)
    {
        // A single diffuse lobe reuses the light sampler and its MIS PDF.
        CoastPoint pt = coastPoint(hit.placement.ocean, -hit.placement.segment.direction);
        RayMarchingSurface sand = {};
        sand.lobeCount = 1;
        sand.weights[0] = 1.f;
        sand.lobes[0].n = pt.ns;
        buildTBN(sand.lobes[0].t, sand.lobes[0].b, pt.ns);
        sand.lobes[0].frostBite.init(coastAlbedo(hit.placement.ocean, pt.p.y), 1.f);
        sand.lobes[0].cookTorrence.init(float3(0.f), 1.f);
        return sand;
    }
#elif USE_SCENE_MESH
    if (hit.placement.instanceID == kSceneMeshInstance)
        return sceneMeshSurface(hit.placement, coneSlope);
#endif
    RayMarchingSurface surface = material.loadSurface(lobeBuffer[NonUniformResourceIndex(hit.payload.bufferIndex)]);
#if VOXEL_INSTANCED_SCENE
    VoxelInstance inst = voxelInstances[hit.placement.instanceID];
    for (uint i=0; i<surface.lobeCount; ++i)
    {
        float3 normal = inst.transformNormal(surface.lobes[i].n);
        float faceScale = length(normal);
        normal /= faceScale;
        float3 tangent = normalize(inst.toWorld(surface.lobes[i].t,0));
        surface.lobes[i].n = normal;
        surface.lobes[i].t = tangent;
        surface.lobes[i].b = cross(normal,tangent);
        // The common abs(det(M)) factor cancels in the conditional material mixture.
        surface.weights[i] *= faceScale;
    }
#endif
    return surface;
}

float3 debugShading(HitResult hit, float3 v)
{
    VisibleMaterialRecord material = loadGBuffer(hit.payload);
    Ellipsoid e = loadPBuffer(hit.payload);
    float result = 0;
    switch (drawMode)
    {
    case ABSDFDrawMode::Normal:
        return hitSurface(hit, material).getMainNormal(v, v) * 0.5 + 0.5;
    case ABSDFDrawMode::Ellipsoid:
        v = localDirection(hit,v);
        float3 localPos = hit.cell - hit.cellInt;
        float3 d = localPos - e.center;
        float3 p = d - v * dot(d, v);
        float3 Bp = mul(e.B, p);
        float3 Bn = mul(e.B, v);
        float denom = max(dot(v, Bn), 1e-8f);
        float val = dot(p, Bp) - (dot(p, Bn) * dot(p, Bn)) / denom;
        float t = 1.0f - safeSqrt(val);
        return pdfToColor(t, 1.0f);
    case ABSDFDrawMode::PolygonsProjArea:
        result = material.polygonsProjAreaFunc.calc(localDirection(hit,v));
        break;
    case ABSDFDrawMode::PrimitiveProjArea:
        result = material.primitiveProjAreaFunc.calc(localDirection(hit,v));
        break;
    case ABSDFDrawMode::InternalVisibility:
    {
        if (internalVisibilityMode == 3) return float3(areaVisibility(hit, maskIncidentDirection));
        if (!hasVisibilityMasks(hit) || internalVisibilityMode == 2) return float3(1);
        VisibilityMaskQuery q = queryVisibilityMask(loadVisibilityMaskPair(hit.payload, localDirection(hit,maskIncidentDirection), localDirection(hit,v)),
            maskLobe, material.lobeCount);
        return q.supported ? float3(q.value) : float3(1, 0, 1);
    }
    case ABSDFDrawMode::TotalArea:
        result = material.area;
        break;
    default:
        break;
    }
    return valueToColor(result);
}

bool sampleNullEvent(float coverage, inout UniformSampleGenerator sg, out float u)
{
    u = 0.0f;
    if (coverage >= 1.0f) return false;
    u = Next(sg);
    return u >= coverage;
}

// Called only for a sampled surface. Its selection probability already accounts for C(v).
float3 shadingDirect(HitResult hit, RayMarchingSurface surface, float3 v, inout UniformSampleGenerator sg,
                     RayCone cone, inout UniformSampleGenerator shadowSg, uint reflectionCount, bool absorbing)
{
    float3 posW = worldHitPoint(hit);
    LightSample ls = {};
    bool valid = sampleSceneLight(posW, v, surface, sg, ls);

    if (!valid || ls.pdf <= 0 || all(ls.h == 0))
        return 0;

    ls.pdf = max(ls.pdf, minPdf);
    // Earlier bounces must consume the same shadow samples for later lighting.
    // At the final surface we can skip the entire query for a zero response.
    float3 mainNormal;
    bool lit = true;
    if (reflectionCount >= MAX_BOUNCE)
    {
#if USE_COAST_MESH
        if (hit.placement.instanceID == kCoastInstance)
        {
            // Coast shading uses the interpolated normal without view weighting.
            mainNormal = surface.lobes[0].n;
            if (dot(mainNormal, ls.l) <= 0.f) return 0;
        }
        else
#endif
        if (!surface.tryGetLitNormal(ls.l, v, mainNormal)) return 0;
    }
    else
    {
        mainNormal = surface.getMainNormal(ls.l, v, lit);
    }
#if USE_OCEAN_MESH && MAX_BOUNCE > 0
    // If path continuation can sample voxel -> water -> sky, exclude that
    // interface from straight-line environment sampling to avoid counting it twice.
    // At the final voxel, keep the direct preview's straight shadow approximation.
    if (oceanEnabled && ls.fromEnvironment && reflectionCount < MAX_BOUNCE)
    {
        RayDesc shadow;
        shadow.Origin = posW + mainNormal * shadowBias;
        shadow.Direction = ls.l;
        shadow.TMin = 0;
        shadow.TMax = 3.402823466e38f;
        if (intersectBoundary(shadow, kWaterMask, absorbing).t > 0) return 0;
    }
#endif
    float visibility = calcLightVisibility(hit, ls.l, mainNormal, ls.distance, cone, shadowSg, lit);

    if (visibility <= 0) return 0;
    float3 response = evalVisibleSurface(surface, hit, ls.l, v, ls.h);
#if USE_OCEAN_MESH
    if (absorbing)
    {
        InstanceRay shadowRay = outgoingInstanceRay(hit, ls.l, mainNormal * shadowBias, cone.bias);
        response *= waterLightTransmittance(shadowRay.origin, ls.l, ls.distance);
    }
#endif
    return visibility * (ls.lightColor * response) / ls.pdf;
}

float4 renderBackground(float3 direction)
{
#if USE_ENV_MAP
    if (renderBackGround)
        return float4(gScene.envMap.eval(direction), 1.0f);
#endif
    return clearColor;
}

#if USE_OCEAN_MESH
float3 oceanEnvironment(float3 direction)
{
#if USE_ENV_MAP
    return gScene.envMap.eval(direction);
#else
    return clearColor.rgb;
#endif
}
#endif

float4 shadingGlobal(HitResult hit, float3 v, inout UniformSampleGenerator sg, RayCone cone, inout UniformSampleGenerator shadowSg)
{
    float3 radiance = 0;
    float3 throughput = 1;
    uint reflectionCount = 0;
    uint transmissionCount = 0;
    bool absorbing = false; // Moana cameras start in air.
#if USE_OCEAN_MESH
    uint oceanEvents = 0;
    bool specularEscape = false;
#endif
#if USE_TRANSMISSION_ROULETTE
    uint consecutiveTransmissions = 0;
#endif

    [loop]
    while (true)
    {
#if USE_OCEAN_MESH
        if (hit.placement.instanceID == kOceanInstance)
        {
            // Keep ideal water interfaces available even in the direct-only preview.
            if (oceanEvents++ >= 8) break;
            InstanceRay ray = {};
            ray.radius = hit.placement.segment.radius + hit.placement.t * cone.tanHalfAngle;
            throughput *= scatterOcean(hit.placement.ocean, -v, Next(sg), ray.origin, ray.direction, absorbing);
            float unused;
            hit = traceInstanceScene(ray, -1, (HitResult)0, cone, -1, OctreeQuery::FirstHit, 0, unused, absorbing);
            if (absorbing)
            {
                if (!hit.hit) break; // An unbounded path in absorbing water has zero throughput.
                throughput *= waterTransmittance(hit.placement.t);
            }
            if (!hit.hit)
                return float4(radiance + throughput * oceanEnvironment(ray.direction), 1);
            if (reflectionLodMode == 1u)
                cone.bias = ray.radius + hit.placement.t * cone.tanHalfAngle;
            v = -ray.direction;
            specularEscape = true;
#if USE_TRANSMISSION_ROULETTE
            consecutiveTransmissions = 0;
#endif
            continue;
        }
#endif
        VisibleMaterialRecord material = {};
        float coverage = 1.f;
#if USE_COAST_MESH
        if (hit.placement.instanceID != kCoastInstance)
#elif USE_SCENE_MESH
        if (hit.placement.instanceID != kSceneMeshInstance)
#endif
        {
            material = loadGBuffer(hit.payload);
#if STOCHASTIC_TRAVERSAL
            if (orderedTraversal)
#endif
                coverage = material.thresholdedCoverage(localDirection(hit,v), transmittanceThreshold, coverageBlend);
        }

#if STOCHASTIC_TRAVERSAL
        // Fast hits are already accepted. Mesh hits have unit coverage.
        bool passThrough = orderedTraversal && !acceptVoxel(hit, hit.placement.instanceID, coverage);
#else
        float coverageSample;
        bool passThrough = sampleNullEvent(coverage, sg, coverageSample);
#endif

        float3 l, h;
        RayCone nextCone = cone;
        if (passThrough)
        {
            if (transmissionCount >= maxTransmission)
                break;
#if USE_TRANSMISSION_ROULETTE
            if (++consecutiveTransmissions == transmissionRouletteStart)
            {
                // Given a null event, (u - C) / (1 - C) is uniform. Reuse it so
                // surviving paths keep the same light and BSDF samples.
                if (coverageSample - coverage >= transmissionRouletteSurvival * (1.0f - coverage))
                    break;
                throughput /= transmissionRouletteSurvival;
            }
#endif
            transmissionCount++;
            l = -v;
            // The discrete event probability cancels its BSDF weight:
            // (1-C)/(1-C) = 1. No PDF clamp, reflection bounce, or roughness spread.
        }
        else
        {
#if USE_EMISSIVE_LIGHTS
            float3 emission;
#if VOXEL_INSTANCED_SCENE
            float tolerance = worldCellLength(hit, v);
#else
            float tolerance = voxelSize.x;
#endif
            if (reflectionCount == 0 && checkHitEmissive(worldHitPoint(hit), tolerance, emission))
                return float4(radiance + throughput * emission, 1.0f);
#endif
            RayMarchingSurface surface = hitSurface(hit, material, cone.tanHalfAngle);
            radiance += throughput * shadingDirect(hit, surface, v, sg, cone, shadowSg, reflectionCount, absorbing);
            // The last allowed surface still receives direct light.
            if (reflectionCount >= MAX_BOUNCE)
                break;

            VoxelScatterSample scatter = surface.sample(v, l, h, sg);
            if (scatter.kind == VoxelScatterKind::Invalid) break;
            float surfacePdf = surface.evalPdf(l, v, h);
            if (surfacePdf <= 0.0f)
                break;

            // C cancels between the surface BSDF and its event probability.
            // The same surface evaluator serves direct light and reflection.
            // Do not apply coverage twice or clamp the conditional PDF.
            throughput *= evalVisibleSurface(surface, hit, l, v, h) / surfacePdf;
            if (all(throughput <= 0.0f))
                break;
            if (reflectionLodMode == 1u)
                nextCone.tanHalfAngle = reflectedConeSlope(cone.tanHalfAngle, scatter, reflectionCount);
            reflectionCount++;
#if USE_OCEAN_MESH
            specularEscape = false;
#endif
#if USE_TRANSMISSION_ROULETTE
            consecutiveTransmissions = 0;
#endif
        }

        HitResult nextHit = traceNextSurface(hit, l, nextCone, passThrough, absorbing);
#if USE_OCEAN_MESH
        if (absorbing)
        {
            if (!nextHit.hit) break;
            // Straight-through traversal reuses the original world ray. Its
            // hit distances are cumulative, unlike a new scattered segment.
            float lengthInWater = nextHit.placement.t - (passThrough ? hit.placement.t : 0.f);
            throughput *= waterTransmittance(lengthInWater);
        }
#endif
        if (!nextHit.hit)
        {
#if USE_OCEAN_MESH
            if (specularEscape)
                return float4(radiance + throughput * oceanEnvironment(l), 1);
#endif
            // A chain of null events still sees the camera background.
            // Environment light after scattering is estimated by direct sampling.
            if (passThrough && reflectionCount == 0)
            {
                float4 background = renderBackground(l);
                return float4(radiance + throughput * background.rgb, background.a);
            }
            break;
        }

        // No scattering spread for a null event, but its footprint still grows
        // with propagation distance. cone.bias is the radius at the current hit.
        if (reflectionLodMode == 1u)
        {
#if VOXEL_INSTANCED_SCENE
            nextCone.bias += max(dot(worldHitPoint(nextHit)-worldHitPoint(hit),l),0.0f) * nextCone.tanHalfAngle;
#else
            nextCone.bias += max(dot(nextHit.cell - hit.cell, l), 0.0f) * nextCone.tanHalfAngle;
#endif
            cone = nextCone;
        }
        hit = nextHit;
        v = -l;
    }
    return float4(radiance, 1.0f);
}


float3 screenCoordToTraceSpace(float2 screenCoord, float NDCDepth)
{
    float4 NDC = float4(2 * screenCoord.x - 1, 1 - 2 * screenCoord.y, NDCDepth, 1);
    float4 temp = mul(invVP, NDC);
    float4 posWorld = temp / temp.w;
#if VOXEL_INSTANCED_SCENE
    return posWorld.xyz;
#else
    return (posWorld.xyz - gridMin) / voxelSize;
#endif
}

float2 randomJitter()
{
    UniformSampleGenerator sg = UniformSampleGenerator(0, frameIndex);
    float2 jitter = Next2(sg) - 0.5f;
    jitter /= pixelCount;
    return jitter;
}

// Simple Lambert + shadow-ray shading for LOD heatmap visualization.
// Samples the scene light and traces a visibility ray; baseColor is the
// LOD heatmap hue modulated by N·L and shadow.
float3 lambertShading(HitResult hit, float3 v, inout UniformSampleGenerator sg, RayCone cone, float3 baseColor, inout UniformSampleGenerator shadowSg)
{
    RayMarchingSurface surface = hitSurface(hit, loadGBuffer(hit.payload));
    float3 posW = worldHitPoint(hit);

    LightSample ls = {};
    bool valid = sampleSceneLight(posW, v, surface, sg, ls);

    // Ambient fallback (no valid light sample)
    float3 ambient = baseColor * 0.04;

    if (!valid || ls.pdf <= 0)
        return ambient;

    float3 N = surface.getMainNormal(ls.l, v);
    float NdotL = saturate(dot(N, ls.l));

    float visibility = calcLightVisibility(hit, ls.l, N, ls.distance, cone, shadowSg);

    // Lambert: diffuse = baseColor * (N·L) * lightColor * visibility / (π * pdf)
    float3 diffuse = baseColor * NdotL * ls.lightColor * visibility * (1.0 / Pi) / max(ls.pdf, minPdf);

    return ambient + diffuse;
}

PsOut renderPixel(float2 texCoord)
{
    PsOut psOut = {};
    uint2 pixel = uint2(texCoord * pixelCount);
    float2 jitter = randomJitter();
    texCoord = saturate(texCoord + jitter);
    float3 from = screenCoordToTraceSpace(texCoord, 0);
    float3 to = screenCoordToTraceSpace(texCoord, 1);
    UniformSampleGenerator sg = UniformSampleGenerator(pixel, frameIndex);
#if VOXEL_INSTANCED_SCENE
    // Both ray endpoints are in world space. Pivot the jittered ray about
    // its focal-plane intersection while preserving near/far clipping.
    if (gScene.camera.data.apertureRadius > 0.f && gScene.camera.data.focalDistance > 0.f)
    {
        float2 u = Next2(sg);
        float phi = 6.28318530718f * u.y;
        float3 offset = gScene.camera.data.apertureRadius * sqrt(u.x) *
            (cos(phi) * normalize(gScene.camera.data.cameraU) + sin(phi) * normalize(gScene.camera.data.cameraV));
        float3 forward = normalize(gScene.camera.data.cameraW) / gScene.camera.data.focalDistance;
        from += offset * (1.f - dot(from - gScene.camera.data.posW, forward));
        to += offset * (1.f - dot(to - gScene.camera.data.posW, forward));
    }
#endif
    float3 delta = to - from;
    float3 direction = normalize(delta);
#ifdef VOXEL_COVERAGE_VIEW
    // The render pass specializes this so ordinary primary rays compile to a first-hit walk.
    const bool coverageView = VOXEL_COVERAGE_VIEW != 0;
#else
    bool coverageView = drawMode == ABSDFDrawMode::Coverage;
#endif
    psOut.color = coverageView ? float4(0, 0, 0, 1) : renderBackground(direction);

    // Primary ray cone: pixel footprint
    // tan(coneHalfAngle) = tan(HalfFovY) / pixelHeight at distance=1
    float coneTan = tanHalfFovY / pixelCount.y;

#if VOXEL_INSTANCED_SCENE
    InstanceRay ray = {};
    ray.origin = from;
    ray.cameraEnd = to;
    ray.direction = direction;
    ray.primary = true;
    RayCone primaryCone = { coneTan, 0.0f };
    float coverage;
    HitResult hit = traceInstanceScene(ray, -1, (HitResult)0, primaryCone, -1,
        coverageView ? OctreeQuery::Coverage : OctreeQuery::FirstHit, 0.0f, coverage);
    bool voxelHit = hit.hit;
#if USE_OCEAN_MESH
    voxelHit = voxelHit && hit.placement.instanceID != kOceanInstance && hit.placement.instanceID != kCoastInstance;
#elif USE_SCENE_MESH
    voxelHit = voxelHit && hit.placement.instanceID != kSceneMeshInstance;
#endif
    uint octreeMaxDepth = voxelHit ? voxelPrototypes[hit.placement.prototypeID].shapeAndDepth.w : 0;
#else
    if (octreeMaxDepth == 0)
        return psOut;
    float2 inOut = clip(float3(0), float3(voxelCount), from, to);
    if (inOut.x < 0)
        return psOut;
    from = from + (inOut.x + 1e-6) * delta;

    // Error: need world space distance
    float initialDistance = (inOut.x + 1e-6) * length(delta);
    RayCone primaryCone = { coneTan, initialDistance * coneTan };
    float coverage;
    HitResult hit = traceOctree(from, direction, -1, 0, primaryLodCone(primaryCone), initialDistance, -1,
                                coverageView ? OctreeQuery::Coverage : OctreeQuery::FirstHit, coverage);
    bool voxelHit = hit.hit;
#endif

    // Optional raw diagnostic for camera calibration. Use the same ray cone
    // as the LOD test at the first intersection, before stochastic coverage.
    if (outputVoxelFootprint)
    {
        psOut.color = 0;
        if (voxelHit)
        {
#if VOXEL_INSTANCED_SCENE
            float distance = hit.placement.t;
            VoxelInstance instance = voxelInstances[hit.placement.instanceID];
            float pitch = voxelPrototypes[hit.placement.prototypeID].originAndPitch.w;
            float cells = 2.f * distance * coneTan * instanceRadialRate(instance, direction, pitch);
            uint prototype = hit.placement.prototypeID;
#else
            float distance = initialDistance + max(dot(hit.cell - from, direction), 0.f);
            float cells = 2.f * distance * coneTan;
            uint prototype = 0;
#endif
            psOut.color = float4(cells, cells / hit.nodeSize, float(prototype + 1), 1.f);
        }
        return psOut;
    }

    if (pickEnabled && all(pixel == selectedPixel))
    {
        VoxelSelection selection = {};
        if (voxelHit)
        {
            selection.valid = 1;
            selection.gbIndex = globalPayloadIndex(hit.payload);
            selection.nodeSize = hit.nodeSize;
            selection.nodeMinCell = hit.nodeMinCell;
            selection.viewDirection = localDirection(hit,-direction);
#if VOXEL_INSTANCED_SCENE
            selection.reserved = hit.placement.instanceID;
            selection.reserved2 = hit.placement.prototypeID;
#endif
        }
        selectedVoxel[0] = selection;
    }

    if (hit.hit)
    {
        // Keep shadow decisions independent of light sampling and path continuation.
        UniformSampleGenerator shadowSg = UniformSampleGenerator(pixel, frameIndex ^ 0x80000000u);
        float3 color = 0;
        switch (drawMode)
        {
        case ABSDFDrawMode::Default:
            // The primary LOD query starts at grid entry. Reflections need the
            // complete incoming radius at the actual first hit inside the grid.
            if (reflectionLodMode == 1u)
#if VOXEL_INSTANCED_SCENE
                primaryCone.bias = hit.placement.t * coneTan;
#else
                primaryCone.bias += max(dot(hit.cell - from, direction), 0.0f) * coneTan;
#endif
            psOut.color = shadingGlobal(hit, -direction, sg, primaryCone, shadowSg);
            return psOut;
        case ABSDFDrawMode::Coverage:
            color = float3(coverage);
            break;
        case ABSDFDrawMode::LODHeatmap:
            break;
        case ABSDFDrawMode::LODLevel:
        {
            float t = saturate(hit.lodLevel / max(float(octreeMaxDepth), 1.0f));
            uint lodLevel = firstbithigh(hit.nodeSize);

            const float3 colors[] = {
                float3(1.0, 1.0, 0.0), // c0: 底部 (黄色)
                float3(0.0, 1.0, 0.0), // c1: 绿色段
                float3(0.0, 1.0, 1.0), // c2: 青色段
                float3(0.0, 0.0, 1.0), // c3: 蓝色段
                float3(1.0, 0.0, 1.0), // c4: 品红色段
                float3(1.0, 0.0, 0.0), // c5: 顶部 (红色)
            };

            float3 baseColor;
            float sectionT; // 当前段内的局部 t 值

            if (t < 0.2f) { // 第1段: 黄色到绿色
                sectionT = t / 0.2f;
                baseColor = lerp(colors[0], colors[1], sectionT);
            } else if (t < 0.4f) { // 第2段: 绿色到青色
                sectionT = (t - 0.2f) / 0.2f;
                baseColor = lerp(colors[1], colors[2], sectionT);
            } else if (t < 0.6f) { // 第3段: 青色到蓝色
                sectionT = (t - 0.4f) / 0.2f;
                baseColor = lerp(colors[2], colors[3], sectionT);
            } else if (t < 0.8f) { // 第4段: 蓝色到品红色
                sectionT = (t - 0.6f) / 0.2f;
                baseColor = lerp(colors[3], colors[4], sectionT);
            } else { // 第5段: 品红色到红色
                sectionT = (t - 0.8f) / 0.2f;
                baseColor = lerp(colors[4], colors[5], sectionT);
            }

            baseColor = colors[min(lodLevel, 5u)]; // Clamp to max color index
            color = lambertShading(hit, -direction, sg, primaryCone, baseColor, shadowSg);
        }
            break;
        default:
            color = debugShading(hit, -direction);
            break;
        }
        psOut.color = float4(color, 1);
    }
    return psOut;
}

PsOut main(float2 texCoord: TEXCOORD, float4 pos: SV_POSITION)
{
#if STOCHASTIC_TRAVERSAL
    UniformSampleGenerator coverageRng = UniformSampleGenerator(uint2(texCoord * pixelCount), frameIndex ^ 0x40000000u);
    uint seed = coverageRng.next();
    PsOut output = {};
    // Rejections behind the nearest accepted hit make the count an upper
    // bound. Only on possible overflow, replay the same keyed decisions in
    // distance order to enforce the path-wide cap without drawing new samples.
    [loop] for (uint attempt = 0; attempt < 2; ++attempt)
    {
        segmentSeed = seed;
        rejectionBound = 0;
        orderedTraversal = STOCHASTIC_TRAVERSAL == 2 || attempt != 0;
        output = renderPixel(texCoord);
        if (rejectionBound <= maxTransmission) break;
    }
    return output;
#else
    return renderPixel(texCoord);
#endif
}
