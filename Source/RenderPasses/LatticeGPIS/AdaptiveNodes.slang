#include "OctreeBounds.slang"

#if GPIS_TABULATED
// Same indices as gField.octreeEntries. Only active tiles have child bounds.
StructuredBuffer<uint> gOctreeBoundMap;
#endif
StructuredBuffer<OctreeBounds> gOctreeBounds;
uniform float gNodeSigma;

float nodeReach(ClipRayGrid grid, int shift)
{
    int size = 1 << shift;
#if GPIS_TABULATED
    grid.cell = (grid.cell & -size) + max(grid.step, 0) * (size - 1);
    grid.cell = min(grid.cell, clipCellCount(grid.level) - 1);
#else
    int3 origin = gField.octreeClipOrigins[grid.level].xyz;
    grid.cell = ((origin + grid.cell) & -size) - origin + max(grid.step, 0) * (size - 1);
    grid.cell = clamp(grid.cell, 0, clipCellCount(grid.level) - 1);
#endif
    float3 f = grid.nextFaces();
    return min(grid.end, min(f.x, min(f.y, f.z)));
}

// All fine Bezier controls up to distance d use an endpoint within d
// and a handle <= min(d, maxPiece)/3. Relative to the actual sampled
// start value, the noise increment is therefore bounded in RMS by
// sqrt(M) * (d + min(d,maxPiece)/3). For the trilinear mean we can also
// use the node range: every fine control is a convex combination of corners.
float boundedDistance(OctreeBounds b, float mean, float value, float margin, float maxPiece)
{
    float magnitude = abs(value) - 2.e-5f * (max(abs(b.meanMin), abs(b.meanMax)) + margin * b.sigmaMax);
    float meanDrop = value > 0.f ? mean - b.meanMin : b.meanMax - mean;
    float rate = margin * b.noiseSlope;
    if (!(magnitude > 0.f) || !isfinite(b.meanSlope + rate)) return 0.f;
    float span = max(magnitude / max(1.e-30f, b.meanSlope + rate),
                     (magnitude - max(0.f, meanDrop)) / max(1.e-30f, rate));
    return .9999f * max(.75f * span, span - maxPiece / 3.f);
}

// Return the entry plane of a cell in the original DDA's arithmetic.
float3 nodeEntryFaces(ClipRayGrid grid, int3 cell)
{
    float3 last = grid.begin + nextVoxelFaces(cell - grid.step, grid.step, grid.p, grid.invD);
    return select(grid.step != 0, last, float3(-1.f));
}

// Never introduce a new interpolation endpoint. Leave the last complete
// cell for the ordinary solver so it produces the shared jet at the next
// potentially intersecting cell exactly as in a fine traversal.
bool adaptiveNodeJump(ClipRayGrid grid, float t, float cellEnd, float mean, float value,
                      float margin, float spacing, out float jump, out int3 nextCell)
{
    jump = t;
    nextCell = grid.cell;
    if (!isfinite(margin)) return false;
#ifdef GPIS_NODE_STATS
    nodeWork.x++;
#endif
    float maxPiece = min(1.733f * grid.voxelWidth, spacing + 2.4e-7f * grid.end);
#if GPIS_TABULATED
    int4 tiles = gField.objectTiles[grid.level];
    int3 tile = grid.cell >> 4;
    uint key = tiles.w + tile.x + tiles.x * (tile.y + tiles.y * tile.z);
    float d = boundedDistance(gOctreeBounds[key], mean, value, margin, maxPiece);
    float target = min(t + d, nodeReach(grid, 4));
    if (target < t + 4.f * grid.voxelWidth)
    {
        uint base = gOctreeBoundMap[key];
        if (base != 0xffffffffu)
        {
            int3 bits = (grid.cell >> 3) & 1;
            uint child = uint(bits.x + 2 * bits.y + 4 * bits.z);
            d = boundedDistance(gOctreeBounds[base + child], mean, value, margin, maxPiece);
            target = max(target, min(t + d, nodeReach(grid, 3)));
        }
    }
#else
    int3 origin = gField.octreeClipOrigins[grid.level].xyz;
    int3 tile = ((origin + grid.cell) >> 3) - (origin >> 3);
    int dim = (gField.clipResolution - 1) / 8 + 1;
    uint key = tile.x + dim * (tile.y + dim * (tile.z + dim * grid.level));
    float d = boundedDistance(gOctreeBounds[key], mean, value, margin, maxPiece);
    float target = min(t + d, nodeReach(grid, 3));
#endif
    if (!(target > cellEnd)) return false;
    nextCell = unifiedCellAfterJump(grid, target);
#if GPIS_TABULATED
    if (target >= grid.end) jump = grid.end;
    else
#endif
    {
        float3 last = nodeEntryFaces(grid, nextCell);
        float entry = max(last.x, max(last.y, last.z));
        if (!(entry > cellEnd && entry <= target)) return false;
        nextCell -= select(last == entry, grid.step, int3(0));
        last = nodeEntryFaces(grid, nextCell);
        jump = max(last.x, max(last.y, last.z));
    }
    // On a clipmap the ordinary solver owns every LOD boundary.
    return jump > cellEnd && jump <= target && (GPIS_TABULATED != 0 || jump < grid.end);
}
