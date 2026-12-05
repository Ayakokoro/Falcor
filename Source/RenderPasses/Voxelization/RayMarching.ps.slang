#include "Voxel/VoxelGrid.slang"
#include "Math/VoxelizationUtility.slang"
#include "VoxelizationShared.slang"
#include "MixLightSampler.slang"
#include "VoxelSelection.slang"
import Rendering.Materials.StandardMaterial;
import Utils.Sampling.UniformSampleGenerator;

#ifndef MAX_BOUNCE
#define MAX_BOUNCE 3
#endif

#ifndef MAX_OCTREE_DEPTH
#define MAX_OCTREE_DEPTH 12
#endif

#ifndef RAY_MARCHING_BUFFER_COUNT
#define RAY_MARCHING_BUFFER_COUNT 1
#endif

#define RAY_BIAS 1e-4f // cell-space t-offset to avoid self-intersection

StructuredBuffer<RayMarchingBSDF> gBuffer[RAY_MARCHING_BUFFER_COUNT];
#if USE_VISIBLE_MATERIAL
StructuredBuffer<uint> visibilityMaskBuffer[RAY_MARCHING_BUFFER_COUNT];
#endif
StructuredBuffer<Ellipsoid> pBuffer[RAY_MARCHING_BUFFER_COUNT];
StructuredBuffer<OctreeNode> octreeBuffer;
#if USE_LEAF_BRICKS
// At LOD 2 each record spans two octree levels (64 leaves in Morton order).
StructuredBuffer<uint3> leafBricks;
#endif

RWStructuredBuffer<VoxelSelection> selectedVoxel;

cbuffer GridData
{
    float3 gridMin;
    float3 voxelSize;
    uint3 voxelCount;
    uint octreeMaxDepth;
}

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
    float4 clearColor;
    uint2 selectedPixel;
    bool pickEnabled;
    float tanHalfFovY;  // tan(FovY / 2), for primary ray cone
    int forcedLOD;      // -1=disabled, 0=finest leaf, N=stop N levels above leaf
    int maxLODLevel;    // cap dynamic LOD stop: -1=no cap, N=never stop coarser than N levels above leaf
    uint availableLODLevels; // generated parent levels; 0 means leaf data only
    uint reflectionLodMode; // 0: inherit hit LOD, 1: material ray cone
    float materialSpreadScale;
    uint gbSplits[RAY_MARCHING_BUFFER_COUNT]; // exclusive global end index per buffer
    float coverageBlend; // 0=raw coverage, 1=fill all empty cavity
#if USE_VISIBLE_MATERIAL
    uint internalVisibilityMode;
    bool visibilityMasksAvailable;
    uint maxTransmission;
#if USE_TRANSMISSION_ROULETTE
    uint transmissionRouletteStart;
    float transmissionRouletteSurvival;
#endif
    float3 maskIncidentDirection;
    uint maskLobe;
#endif
}

// Ray cone: represents the angular footprint of a ray
// Half-angle tangent grows with BSDF roughness at each bounce
struct RayCone
{
    float tanHalfAngle; // tan(θ/2), where θ is the cone's full opening angle
    float bias;         // footprint radius at ray origin (cell-space), inherited from previous bounces
};

struct HitResult
{
    bool hit;
    int3 cellInt;    // in LOD-0 coordinate space
    float3 cell;     // in LOD-0 coordinate space
    uint gbIndex;    // gBuffer offset at leaf node
    uint nodeSize;   // size in LOD-0 cells of the node where hit occurred (1=leaf, >1=LOD stop)
    float lodLevel;  // continuous LOD = log2(footprint), clamped to ≥0; 0=leaf
    int3 nodeMinCell; // Actual traversed node, independent of rounding at its exit face.
    uint transmissionParent; // Mid-tree ancestor of this hit. Zero selects the root.
};

struct PsOut
{
    float4 color : SV_Target0;
};

bool outsideGrid(int3 cellInt)
{
    return any(cellInt < int3(0)) || any(cellInt >= (int3)voxelCount);
}

uint getBufferIndex(uint globalIdx)
{
    [unroll]
    for (uint i = 0; i < RAY_MARCHING_BUFFER_COUNT; ++i)
    {
        if (globalIdx < gbSplits[i])
            return i;
    }
    return RAY_MARCHING_BUFFER_COUNT - 1;
}

uint getBufferOffset(uint globalIdx, uint bufferIndex)
{
    return globalIdx - (bufferIndex == 0 ? 0 : gbSplits[bufferIndex - 1]);
}

RayMarchingBSDF loadGBuffer(uint globalIdx)
{
    uint bufferIndex = getBufferIndex(globalIdx);
    return gBuffer[bufferIndex][getBufferOffset(globalIdx, bufferIndex)];
}

Ellipsoid loadPBuffer(uint globalIdx)
{
    uint bufferIndex = getBufferIndex(globalIdx);
    return pBuffer[bufferIndex][getBufferOffset(globalIdx, bufferIndex)];
}

#if USE_VISIBLE_MATERIAL
VisibilityMaskPair loadVisibilityMaskPair(uint index, float3 l, float3 v)
{
    if (!visibilityMasksAvailable) return (VisibilityMaskPair)0;
    uint buffer = getBufferIndex(index);
    uint first = getBufferOffset(index, buffer) * kVisibilityMaskWordsPerRecord;
    return loadVisibilityMaskPair(visibilityMaskBuffer[buffer], first, l, v);
}

float3 evalVisibleSurface(RayMarchingBSDF bsdf, uint index, float3 l, float3 v, float3 h)
{
    VisibilityMaskPair pair = {};
#if CHECK_VISIBILITY
    if (internalVisibilityMode == 1 && visibilityMasksAvailable)
        pair = loadVisibilityMaskPair(index, l, v);
#endif
    return evalRayMarchingSurface(bsdf, l, v, h, true,
        internalVisibilityMode, visibilityMasksAvailable, pair);
}
#endif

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

HitResult rayHitTE(Ellipsoid ellipsoid, float3 cell, float3 direction, int3 cellInt, uint gbIndex, uint nodeSize)
{
    // Compute node-local coordinates for ellipsoid intersection.
    // Ellipsoid is defined in node-local [0,1]³ space (fitted over the entire node),
    // but the incoming coordinates are in LOD-0 cell space.
    // Convert to node-local space, intersect, then convert back to LOD-0.
    int3 nodeMinCell = (cellInt / int3((int)nodeSize)) * int3((int)nodeSize);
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

    HitResult result = { inOut.x >= 0, hitCellInt, hitCell, gbIndex, nodeSize, 0.0f, nodeMinCell, 0 };
    return result;
}

HitResult rayHitVoxel(float3 cell, float3 direction, int3 cellInt, uint gbIndex, uint nodeSize)
{
#if !CHECK_ELLIPSOID
    return { true, cellInt, cellInt + 0.5f, gbIndex, nodeSize, 0.0f, (cellInt / int(nodeSize)) * int(nodeSize), 0 };
#else
    Ellipsoid ellipsoid = loadPBuffer(gbIndex);
    HitResult hit = rayHitTE(ellipsoid, cell, direction, cellInt, gbIndex, nodeSize);
    if (hit.hit)
        return hit;
#endif
    return { false, cellInt, cellInt + 0.5f, 0, nodeSize, 0.0f, int3(0), 0 };
}

// --- Parametric octree traversal (negative direction DDA) ---
// Follows the Revelles 2000 parametric approach: axes are mirrored so that
// the ray always travels in the negative direction (d < 0 everywhere).
// Coordinate space: normalized to [1,2]³.
// Stack stores one entry per octree level, not per node.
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
HitResult traceOctree(float3 from, float3 direction, float maxDistance, uint ignoreNodeSize, RayCone cone, float initialDistance, int fixedLod,
                      OctreeQuery query, out float coverage, float shadowSample = 0.0f,
                      uint transmissionParent = 0, int3 previousNodeMin = int3(0), bool straightThrough = false)
{
    coverage = 0.0f;
    HitResult firstHit = {};
    const bool adaptiveReflection = fixedLod < 0 && ignoreNodeSize > 0;
    direction = normalizeSafe(direction);
    if (all(direction == float3(0)))
        return { false, int3(from), from, 0, 0, 0.0f, int3(0), 0 };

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
        if (adaptiveReflection && outsideGrid(int3(floor(rayOrigin)))) return firstHit;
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
        return { false, int3(0), float3(0), 0, 0, 0.0f, int3(0), 0 };

    // ===== Phase 4: initialize state machine =====
    int2 stack[S_MAX + 1];

    uint parent = 0;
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
            parent = hitParent = transmissionParent;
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
    bool useLeafBricks = straightThrough && fixedLod == 0 && forcedLOD <= 0 && subtreeLod >= 2;
    uint3 brick = uint3(0);
    if (useLeafBricks && insideCachedParent && subtreeLod == 2)
        brick = leafBricks[parent - firstBrickNode];
#endif

    // Save entry parametric t for cumulative distance calculation.
    // t_min is the parametric t at which the ray enters the root [1,2] cube,
    // and stays constant while t_min advances cell-by-cell.  Using t_entry
    // guarantees worldDist grows monotonically along the ray instead of
    // resetting per cell.
    precise float t_entry = t_min;

    // ===== Phase 5: main traversal loop (INTERSECT → PUSH | ADVANCE → POP) =====
    // At level d a line crosses at most 3 * 2^d cells. Summing all
    // levels bounds the full coverage walk, including internal nodes.
    uint maxIter = rootSize * (query == OctreeQuery::FirstHit ? 3u : 6u) + 64u;
    uint iter = 0;

    while (scale < S_MAX)
    {
        if (++iter > maxIter) break;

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
            uint group = nodeLOD == 1 ? child_shift : parent;
            uint word = group < 4 ? brick.x : brick.y;
            uint shift = (group & 3u) * 8u;
            if (nodeLOD == 1)
            {
                childNode.childMask = (word >> shift) & 255u;
                childExists = childNode.childMask != 0;
                childgbIdx = group;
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
            OctreeNode node = octreeBuffer[parent];
            childExists = (node.childMask & (1u << child_shift)) != 0;
            if (childExists && t_min <= t_max)
            {
                childgbIdx = node.childBase + countbits(node.childMask & ((1u << child_shift) - 1));
                childNode = octreeBuffer[childgbIdx];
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

            bool atFixedLevel = (forcedLOD > 0 && (int)nodeLOD == forcedLOD) || (int)nodeLOD == fixedLod;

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
                atFixedLevel = forcedLOD >= 0 && (int)nodeLOD <= forcedLOD;
            }
            float footprint = cone.bias + max(worldDist, 0.0f) * cone.tanHalfAngle;
            bool lodLevelOK  = (maxLODLevel < 0) || ((int)nodeLOD <= maxLODLevel);
            bool dynamicStop = (fixedLod < 0) && (!adaptiveReflection || forcedLOD < 0) && lodLevelOK &&
                               (footprint > (float)nodeSize);

            // Straight-through rays use a fixed LOD. Intermediate structural
            // nodes can be traversed without fetching their material record.
            bool shouldStop = false;
            if (!containsSource && (isLeaf || atFixedLevel || dynamicStop) && nodeLOD <= availableLODLevels)
                shouldStop = loadGBuffer(childNode.dataIndex).area > 0.0f;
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

                if (!outsideGrid(cellInt))
                {
                    uint gbIndex = childNode.dataIndex;

                    HitResult hit = rayHitVoxel(hitCell, direction, cellInt, gbIndex, nodeSize);
                    if (hit.hit)
                    {
#if CHECK_ELLIPSOID
                        // The last node can straddle a finite light's endpoint. Its ellipsoid can lie beyond it.
                        if (maxDistance > 0 && dot(hit.cell - from, direction) > maxDistance) return firstHit;
#endif
                        hit.lodLevel = log2(max(footprint, 1.0f));
                        if (nodeLOD < subtreeLod) hit.transmissionParent = hitParent;
                        if (query == OctreeQuery::FirstHit) return hit;

                        RayMarchingBSDF bsdf = loadGBuffer(gbIndex);
                        if (query == OctreeQuery::Shadow)
                        {
                            bsdf.updateCoverage(-direction, transmittanceThreshold, coverageBlend);
                            coverage += (1.0f - coverage) * bsdf.coverage;
                            // One uniform threshold samples the first blocker along the whole connection.
                            if (shadowSample < coverage) return hit;
                        }
                        else
                        {
                            if (!firstHit.hit) firstHit = hit;
                            float c = bsdf.calcCoverage(-direction, coverageBlend);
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
            bool wantPush = (!isLeaf && !forcedStop) && (t_min <= tv_max)
                         && (exhaustedParent == 0 || nodeLOD != subtreeLod || childgbIdx != exhaustedParent);

#if USE_LEAF_BRICKS
            if (wantPush && useLeafBricks && nodeLOD == 2)
            {
                brick = leafBricks[childgbIdx - firstBrickNode];
            }
#endif
            if (wantPush)
            {
                if (tc_max < h)
                {
                    stack[scale] = int2(parent, asint(t_max));
                }

                h = tc_max;

                parent = childgbIdx;
                if (nodeLOD == subtreeLod) hitParent = parent;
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
            if (scale >= S_MAX) break;
            if (insideCachedParent && scale >= subtreeScale)
            {
                // Reconstruct missing outer stack entries with the same split and
                // edge/corner tie decisions as a root walk. Skip the tested subtree.
                insideCachedParent = false;
                exhaustedParent = transmissionParent;
                parent = hitParent = 0;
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

            int2 stackEntry = stack[scale];
            parent = (uint)stackEntry.x;
            t_max = asfloat(stackEntry.y);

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

HitResult rayMarching(float3 from, float3 direction, float maxDistance, uint ignoreNodeSize, RayCone cone, float initialDistance, int fixedLod,
                      uint transmissionParent = 0, int3 previousNodeMin = int3(0), bool straightThrough = false)
{
    float unusedCoverage;
    return traceOctree(from, direction, maxDistance, ignoreNodeSize, cone, initialDistance, fixedLod, OctreeQuery::FirstHit,
                       unusedCoverage, 0.0f, transmissionParent, previousNodeMin, straightThrough);
}

HitResult traceNextSurface(HitResult hit, float3 direction, RayCone cone, bool straightThrough)
{
    int lod = !straightThrough && reflectionLodMode == 1u ? -1 : (int)firstbithigh(hit.nodeSize);
    return rayMarching(hit.cell, direction, -1, hit.nodeSize, cone, 0, lod,
                       straightThrough ? hit.transmissionParent : 0, hit.nodeMinCell, straightThrough);
}

float calcTrasmissionVisibility(HitResult hit, float3 direction, RayCone cone)
{
    hit = rayMarching(hit.cell, direction, -1, hit.nodeSize, cone, 0, (int)firstbithigh(hit.nodeSize));
    return hit.hit ? 0 : 1;
}

float calcLightVisibility(HitResult hit, float3 direction, float3 mainNormal, float distance, RayCone cone, inout UniformSampleGenerator shadowSg)
{
    float ignoreDistance = 2;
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
    float coverage;
    HitResult blocker = traceOctree(from, direction, maxDistance, hit.nodeSize, cone, 0, lod,
                                    OctreeQuery::Shadow, coverage, sampleNext1D(shadowSg));
#else
    HitResult blocker = rayMarching(from, direction, maxDistance, hit.nodeSize, cone, 0, lod);
#endif
    return blocker.hit ? 0 : 1;
}

float3 debugShading(HitResult hit, float3 v)
{
    uint offset = hit.gbIndex;
    RayMarchingBSDF bsdf = loadGBuffer(offset);
    Ellipsoid e = loadPBuffer(offset);
    float result = 0;
    switch (drawMode)
    {
    case ABSDFDrawMode::Normal:
        #if USE_VISIBLE_MATERIAL
        return bsdf.surface.getMainNormal(v, v) * 0.5 + 0.5;
#else
        return bsdf.surface.getMainNormal(v) * 0.5 + 0.5;
#endif
    case ABSDFDrawMode::Ellipsoid:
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
        result = bsdf.polygonsProjAreaFunc.calc(v);
        break;
    case ABSDFDrawMode::TotalProjArea:
        result = bsdf.totalProjAreaFunc.calc(v);
        break;
    case ABSDFDrawMode::PrimitiveProjArea:
        result = bsdf.primitiveProjAreaFunc.calc(v);
        break;
    case ABSDFDrawMode::InternalVisibility:
#if USE_VISIBLE_MATERIAL
        if (internalVisibilityMode == 2) return float3(1);
        if (internalVisibilityMode == 1)
        {
            VisibilityMaskQuery q = queryVisibilityMask(loadVisibilityMaskPair(hit.gbIndex, maskIncidentDirection, v),
                maskLobe, bsdf.surface.lobeCount);
            return q.supported ? float3(q.value) : float3(1, 0, 1);
        }
#endif
        result = bsdf.calcInternalVisibility(v);
        break;
    case ABSDFDrawMode::TotalArea:
        result = bsdf.area;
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
float3 shadingDirect(HitResult hit, RayMarchingBSDF BSDF, float3 v, inout UniformSampleGenerator sg, RayCone cone, inout UniformSampleGenerator shadowSg)
{
    float3 posW = gridMin + hit.cell * voxelSize;
    LightSample ls = {};
    bool valid = sampleLight(posW, v, BSDF, sg, ls);

    if (!valid || ls.pdf <= 0 || all(ls.h == 0))
        return 0;

    ls.pdf = max(ls.pdf, minPdf);
#if USE_VISIBLE_MATERIAL
    float3 mainNormal = BSDF.surface.getMainNormal(ls.l, v);
#else
    float3 mainNormal = BSDF.surface.getMainNormal(ls.l);
#endif
    float visibility = calcLightVisibility(hit, ls.l, mainNormal, ls.distance / voxelSize.x, cone, shadowSg);

    if (visibility <= 0) return 0;
#if USE_VISIBLE_MATERIAL
    float3 surface = evalVisibleSurface(BSDF, hit.gbIndex, ls.l, v, ls.h);
#else
    float3 surface = BSDF.surface.eval(ls.l, v, ls.h) * BSDF.calcInternalVisibility(ls.l);
#endif
    return visibility * (ls.lightColor * surface) / ls.pdf;
}

#if USE_VISIBLE_MATERIAL
float3 shadingGlobal(HitResult hit, float3 v, inout UniformSampleGenerator sg, RayCone cone, inout UniformSampleGenerator shadowSg)
{
    float3 radiance = 0;
    float3 throughput = 1;
    uint reflectionCount = 0;
    uint transmissionCount = 0;
#if USE_TRANSMISSION_ROULETTE
    uint consecutiveTransmissions = 0;
#endif

    [loop]
    while (true)
    {
        uint offset = hit.gbIndex;
        RayMarchingBSDF BSDF = loadGBuffer(offset);
        BSDF.updateCoverage(v, transmittanceThreshold, coverageBlend);

        float coverageSample;
        bool passThrough = sampleNullEvent(BSDF.coverage, sg, coverageSample);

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
                if (coverageSample - BSDF.coverage >= transmissionRouletteSurvival * (1.0f - BSDF.coverage))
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
            if (reflectionCount == 0 && checkHitEmissive(gridMin + hit.cell * voxelSize, voxelSize.x, emission))
                return radiance + throughput * emission;
#endif
            radiance += throughput * shadingDirect(hit, BSDF, v, sg, cone, shadowSg);
            // The last allowed surface still receives direct light.
            if (reflectionCount >= MAX_BOUNCE)
                break;

            VoxelScatterSample scatter = BSDF.surface.sample(v, l, h, sg);
            if (scatter.kind == VoxelScatterKind::Invalid) break;
            float surfacePdf = BSDF.surface.evalPdf(l, v, h);
            if (surfacePdf <= 0.0f)
                break;

            // C cancels between the surface BSDF and its event probability.
            // The same surface evaluator serves direct light and reflection.
            // Do not apply coverage twice or clamp the conditional PDF.
            throughput *= evalVisibleSurface(BSDF, offset, l, v, h) / surfacePdf;
            if (all(throughput <= 0.0f))
                break;
            if (reflectionLodMode == 1u)
                nextCone.tanHalfAngle = reflectedConeSlope(cone.tanHalfAngle, scatter, reflectionCount);
            reflectionCount++;
#if USE_TRANSMISSION_ROULETTE
            consecutiveTransmissions = 0;
#endif
        }

        HitResult nextHit = traceNextSurface(hit, l, nextCone, passThrough);
        if (!nextHit.hit)
        {
#if USE_ENV_MAP
            // Reflected environment lighting is already estimated by direct
            // light sampling. Only the camera's uninterrupted null chain adds
            // an environment endpoint, to avoid counting reflected light twice.
            if (passThrough && reflectionCount == 0)
                radiance += throughput * gEnvMapSampler.eval(l);
#endif
            break;
        }

        // No scattering spread for a null event, but its footprint still grows
        // with propagation distance. cone.bias is the radius at the current hit.
        if (reflectionLodMode == 1u)
        {
            nextCone.bias += max(dot(nextHit.cell - hit.cell, l), 0.0f) * nextCone.tanHalfAngle;
            cone = nextCone;
        }
        hit = nextHit;
        v = -l;
    }
    return radiance;
}

#else
float3 shading(uint offset, float3 l, float3 v, float3 h, float3 lightColor)
{
    RayMarchingBSDF BSDF = loadGBuffer(offset);
    BSDF.updateCoverage(v, transmittanceThreshold, coverageBlend);
    return lightColor * BSDF.eval(l, v, h);
}

float3 shadingGlobal(HitResult hit, float3 v, inout UniformSampleGenerator sg, RayCone cone, inout UniformSampleGenerator shadowSg)
{
    HitResult[MAX_BOUNCE + 1] hits;
    float3[MAX_BOUNCE + 1] ls;
    float3[MAX_BOUNCE + 1] hs;
    float[MAX_BOUNCE + 1] pdfs;
    bool[MAX_BOUNCE + 1] surfaceEvents;
    uint bounce = MAX_BOUNCE;
    uint shadingPointCount = bounce + 1;
    uint reflectionCount = 0;
    hits[0] = hit;
    bool leaveGrid = false;
#if USE_EMISSIVE_LIGHTS
    float3 cameraEmission = 0;
    bool hitCameraEmitter = false;
#endif

    for (int i = 0; i <= bounce; i++)
    {
        uint offset = hits[i].gbIndex;
        RayMarchingBSDF BSDF = loadGBuffer(offset);
        float3 currentV = i == 0 ? v : -ls[i - 1];
        BSDF.updateCoverage(currentV, transmittanceThreshold, coverageBlend);
        float eventSample;
        bool straightThrough = sampleNullEvent(BSDF.coverage, sg, eventSample);
        surfaceEvents[i] = !straightThrough;
#if USE_EMISSIVE_LIGHTS
        if (!straightThrough && reflectionCount == 0 &&
            checkHitEmissive(gridMin + hits[i].cell * voxelSize, voxelSize.x, cameraEmission))
        {
            hitCameraEmitter = true;
            shadingPointCount = i + 1;
            break;
        }
#endif
        if (i == bounce) break;

        VoxelScatterSample scatter;
        if (straightThrough)
            scatter = BSDF.delta.sample(currentV, ls[i], hs[i], sg);
        else
            scatter = BSDF.surface.sample(currentV, ls[i], hs[i], sg);

        pdfs[i] = BSDF.evalPdf(ls[i], currentV, hs[i]);
        if (pdfs[i] <= 0)
        {
            shadingPointCount = i + 1;
            break;
        }
        pdfs[i] = max(pdfs[i], minPdf);

        if (!straightThrough && scatter.kind != VoxelScatterKind::Invalid)
        {
            if (reflectionLodMode == 1u)
                cone.tanHalfAngle = reflectedConeSlope(cone.tanHalfAngle, scatter, reflectionCount);
            reflectionCount++;
        }
        hits[i + 1] = traceNextSurface(hits[i], ls[i], cone, straightThrough);
        if (!hits[i + 1].hit)
        {
            leaveGrid = true;
            shadingPointCount = i + 1;
            break;
        }
        if (reflectionLodMode == 1u)
            cone.bias += max(dot(hits[i + 1].cell - hits[i].cell, ls[i]), 0.0f) * cone.tanHalfAngle;
    }

    float3 reflectLights[MAX_BOUNCE + 1];
    for (int i = shadingPointCount - 1; i >= 0; i--)
    {
#if USE_EMISSIVE_LIGHTS
        if (hitCameraEmitter && i == shadingPointCount - 1)
        {
            reflectLights[i] = cameraEmission;
            continue;
        }
#endif
        reflectLights[i] = 0;
        HitResult currentHit = hits[i];
        uint currentOffset = currentHit.gbIndex;
        float3 currentV = i == 0 ? v : -ls[i - 1];

        if (surfaceEvents[i])
            reflectLights[i] += shadingDirect(currentHit, loadGBuffer(currentOffset), currentV, sg, cone, shadowSg);
        if (i == shadingPointCount - 1)
        {
#if USE_ENV_MAP
            if (leaveGrid && all(hs[i] == 0))
            {
                float3 incidentLight = gEnvMapSampler.eval(ls[i]);
                reflectLights[i] += shading(currentOffset, ls[i], currentV, hs[i], incidentLight) / pdfs[i];
            }
#endif
        }
        else
        {
            if (pdfs[i] <= 0)
                continue;
            HitResult nextHit = hits[i + 1];
            if (nextHit.hit)
            {
                float3 incidentLight = reflectLights[i + 1];
                // Clamp fireflies from low-pdf BSDF samples:
                // a lit diffuse surface is ~0.25, so 10.0 catches spikes
                // while leaving normal indirect paths untouched.
                incidentLight = min(incidentLight, 10.0);
                reflectLights[i] += shading(currentOffset, ls[i], currentV, hs[i], incidentLight) / pdfs[i];
            }
        }
    }
    return reflectLights[0];
}

#endif

float3 screenCoordToCell(float2 screenCoord, float NDCDepth)
{
    float4 NDC = float4(2 * screenCoord.x - 1, 1 - 2 * screenCoord.y, NDCDepth, 1);
    float4 temp = mul(invVP, NDC);
    float4 posWorld = temp / temp.w;
    float3 cell = (posWorld.xyz - gridMin) / voxelSize;
    return cell;
}

float2 randomJitter()
{
    UniformSampleGenerator sg = UniformSampleGenerator(0, frameIndex);
    float2 jitter = Next2(sg) - 0.5f;
    jitter /= pixelCount;
    return jitter;
}

float4 renderBackground(float3 direction)
{
#if USE_ENV_MAP
    if (renderBackGround)
    {
        float3 color = gScene.envMap.eval(direction);
        return float4(color, 1);
    }
#endif
    return clearColor;
}

// Simple Lambert + shadow-ray shading for LOD heatmap visualization.
// Samples the scene light and traces a visibility ray; baseColor is the
// LOD heatmap hue modulated by N·L and shadow.
float3 lambertShading(HitResult hit, float3 v, inout UniformSampleGenerator sg, RayCone cone, float3 baseColor, inout UniformSampleGenerator shadowSg)
{
    RayMarchingBSDF BSDF = loadGBuffer(hit.gbIndex);
    float3 posW = gridMin + hit.cell * voxelSize;

    LightSample ls = {};
    bool valid = sampleLight(posW, v, BSDF, sg, ls);

    // Ambient fallback (no valid light sample)
    float3 ambient = baseColor * 0.04;

    if (!valid || ls.pdf <= 0)
        return ambient;

#if USE_VISIBLE_MATERIAL
    float3 N = BSDF.surface.getMainNormal(ls.l, v);
#else
    float3 N = BSDF.surface.getMainNormal(ls.l);
#endif
    float NdotL = saturate(dot(N, ls.l));

    float visibility = calcLightVisibility(hit, ls.l, N, ls.distance / voxelSize.x, cone, shadowSg);

    // Lambert: diffuse = baseColor * (N·L) * lightColor * visibility / (π * pdf)
    float3 diffuse = baseColor * NdotL * ls.lightColor * visibility * (1.0 / Pi) / max(ls.pdf, minPdf);

    return ambient + diffuse;
}

PsOut main(float2 texCoord: TEXCOORD, float4 pos: SV_POSITION)
{
    PsOut psOut = {};
    uint2 pixel = uint2(texCoord * pixelCount);
    float2 jitter = randomJitter();
    texCoord = saturate(texCoord + jitter);
    float3 from = screenCoordToCell(texCoord, 0);
    float3 to = screenCoordToCell(texCoord, 1);
    float3 delta = to - from;
    float3 direction = normalize(delta);
#ifdef VOXEL_COVERAGE_VIEW
    // The render pass specializes this so ordinary primary rays compile to a first-hit walk.
    const bool coverageView = VOXEL_COVERAGE_VIEW != 0;
#else
    bool coverageView = drawMode == ABSDFDrawMode::Coverage;
#endif
    psOut.color = coverageView ? float4(0, 0, 0, 1) : renderBackground(direction);

    if (octreeMaxDepth == 0)
        return psOut;

    float2 inOut = clip(float3(0), float3(voxelCount), from, to);
    if (inOut.x < 0)
        return psOut;

    // Primary ray cone: pixel footprint
    // tan(coneHalfAngle) = tan(HalfFovY) / pixelHeight at distance=1
    float coneTan = tanHalfFovY / pixelCount.y;

    UniformSampleGenerator sg = UniformSampleGenerator(pixel, frameIndex);
    from = from + (inOut.x + 1e-6) * delta;

    // Error: need world space distance
    float initialDistance = (inOut.x + 1e-6) * length(delta);
    RayCone primaryCone = { coneTan, initialDistance * coneTan };
    float coverage;
    HitResult hit = traceOctree(from, direction, -1, 0, primaryCone, initialDistance, -1,
                                coverageView ? OctreeQuery::Coverage : OctreeQuery::FirstHit, coverage);

    if (pickEnabled && all(pixel == selectedPixel))
    {
        VoxelSelection selection = {};
        if (hit.hit)
        {
            selection.valid = 1;
            selection.gbIndex = hit.gbIndex;
            selection.nodeSize = hit.nodeSize;
            selection.nodeMinCell = hit.nodeMinCell;
            selection.viewDirection = -direction;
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
                primaryCone.bias += max(dot(hit.cell - from, direction), 0.0f) * coneTan;
            color = shadingGlobal(hit, -direction, sg, primaryCone, shadowSg);
            break;
        case ABSDFDrawMode::Coverage:
            color = float3(coverage);
            break;
        case ABSDFDrawMode::LODHeatmap:
        {
            Ellipsoid e = loadPBuffer(hit.gbIndex);
            RayMarchingBSDF bsdf = loadGBuffer(hit.gbIndex);

            RayMarchingSurface surface = bsdf.surface;


        }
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
