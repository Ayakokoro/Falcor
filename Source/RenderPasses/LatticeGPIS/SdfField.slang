#ifndef GPIS_TABULATED
#define GPIS_TABULATED 0
#endif
#ifdef GPIS_JOINT
#include "JointGrid.slang"
#endif
#ifndef GPIS_MESH_CLIPMAP
#define GPIS_MESH_CLIPMAP 0
#endif
#ifndef GPIS_UNIFIED_FIELD
#define GPIS_UNIFIED_FIELD 0
#endif
#ifndef GPIS_BAKED_MOUNTAIN
#define GPIS_BAKED_MOUNTAIN 0
#endif
#ifndef GPIS_BAKED_CLOUD
#define GPIS_BAKED_CLOUD 0
#endif
#ifndef GPIS_FIXED_CLOUD_PAIR
#define GPIS_FIXED_CLOUD_PAIR 0
#endif
#ifndef GPIS_CLOUD_PAIR_SPACING
#define GPIS_CLOUD_PAIR_SPACING 0
#endif
#ifndef GPIS_FIXED_CLOUD_GRID
#define GPIS_FIXED_CLOUD_GRID GPIS_FIXED_CLOUD_PAIR
#endif
#ifndef GPIS_BAKED_MATERIAL
#define GPIS_BAKED_MATERIAL 0
#endif
#ifndef GPIS_SDF_LOD
#define GPIS_SDF_LOD 0
#endif
#ifndef GPIS_SPATIAL_FIT
#define GPIS_SPATIAL_FIT 0
#endif
#ifndef GPIS_GRADIENT_MOMENTS
#define GPIS_GRADIENT_MOMENTS 0
#endif
#ifndef GPIS_MULTISCALE_ACF
#define GPIS_MULTISCALE_ACF 0
#endif
#ifndef GPIS_KERNEL_PAIR
#define GPIS_KERNEL_PAIR 0
#endif
#ifndef GPIS_MIXTURE
#define GPIS_MIXTURE 0
#endif
#ifndef GPIS_SIGNED_PHASE
#define GPIS_SIGNED_PHASE 0
#endif
#define GPIS_NATIVE_GRID ((GPIS_BAKED_MOUNTAIN != 0) || (GPIS_SDF_LOD != 0) || (GPIS_BAKED_CLOUD != 0))

#if GPIS_UNIFIED_FIELD
typedef float4 ClipNodeValue; // mean, amplitude, correlation length, cloud weight
#else
typedef float ClipNodeValue;
#endif

// Texels are SDF samples at integer index positions (OpenVDB node convention).
struct SdfCell
{
    // x varies fastest inside each z plane.
    float4 z0;
    float4 z1;

    float value(float3 p)
    {
        float4 xy = lerp(z0, z1, p.z);
        float2 y = lerp(xy.xz, xy.yw, p.x);
        return lerp(y.x, y.y, p.y);
    }

    float3 gradient(float3 p)
    {
        float4 xy = lerp(z0, z1, p.z);
        float2 y = lerp(xy.xz, xy.yw, p.x);
        float4 dz = z1 - z0;
        float2 yz = lerp(dz.xz, dz.yw, p.x);
        return float3(lerp(xy.y - xy.x, xy.w - xy.z, p.y), y.y - y.x, lerp(yz.x, yz.y, p.y));
    }
};

#if GPIS_SPATIAL_FIT
struct SpatialPrecision
{
    float4 diagonal, offDiagonal; // xx, yy, zz and xy, xz, yz in world units
};
#endif

struct SdfField
{
    float3 boundsMin;
    float3 boundsMax;
#if GPIS_MESH_CLIPMAP
    // Each level occupies N consecutive Z slices in the atlas. Its local
    // (0,0,0) maps to the ring offset, so moving a window reuses old nodes.
    Texture3D<ClipNodeValue> clipValues;
#if GPIS_NATIVE_GRID
#if GPIS_TABULATED
    uint objectCount;
    float groundY;
    int4 objectCells[2], sigmaMask[2], ellMask[2];
    float3 validCells[2]; // Ray box can end inside the last interpolation cell.
    int4 objectTiles[2]; // 16-cell octree cache dimensions and base index per object
    float4 objectColor[2], objectParams[2];
    Texture3D<float> mean0, sigma0, ell0, mean1, sigma1, ell1;
#endif
    int3 mountainCells;
    Texture3D<float> mountainMean, mountainSigma, mountainEll;
#if GPIS_FIXED_CLOUD_PAIR
    Texture3D<float> cloudAngle; // asin(sqrt(long variance share)), in radians
#endif
#if GPIS_SIGNED_PHASE
    Texture3D<float> signedPhase;
#endif
    float2 mountainParameters;
    uint mountainFitted;
#if GPIS_SPATIAL_FIT
    StructuredBuffer<SpatialPrecision> spatialPrecision;
#if GPIS_KERNEL_PAIR || GPIS_MIXTURE
    StructuredBuffer<SpatialPrecision> secondPrecision;
#endif
#if GPIS_MIXTURE
    Texture3D<float> secondMean, secondSigma;
    float mixtureWeight; // Probability of the first GP for the entire path.
#endif
    float2 spatialEllBounds;
    uint spatialEnabled;
#endif
#endif
    int clipCount;
    int clipFirstLevel;
    int clipResolution;
    float4 clipLevels[12]; // lower corner in world space and world-space voxel width
    int4 clipOffsets[12];
#if GPIS_UNIFIED_FIELD
    StructuredBuffer<uint> octreeNodes;
    StructuredBuffer<uint> octreeEntries;
    uint octreeNodeCount;
    float octreeMaxLength;
    int4 octreeClipOrigins[12]; // absolute integer origins relative to the common root, in each level's cells
#endif
#else
    Texture3D<float> values;
    float3 worldOrigin;
    float4x4 worldToIndex;
    int3 indexMax;

    float3 worldToIndexPoint(float3 p) { return mul((float3x3)worldToIndex, p - worldOrigin); }
    float3 worldToIndexDir(float3 d) { return mul((float3x3)worldToIndex, d); }
    float3 worldGradient(float3 indexGradient) { return mul(indexGradient, (float3x3)worldToIndex); }

    SdfCell loadCell(int3 corner)
    {
        int3 i = clamp(corner, int3(0), indexMax - 1);
        SdfCell cell;
        cell.z0 = float4(values[i], values[i + int3(1, 0, 0)], values[i + int3(0, 1, 0)], values[i + int3(1, 1, 0)]);
        cell.z1 = float4(values[i + int3(0, 0, 1)], values[i + int3(1, 0, 1)], values[i + int3(0, 1, 1)], values[i + 1]);
        return cell;
    }
#endif
};

#if GPIS_MESH_CLIPMAP
// Access level metadata through the parameter block, including inside the
// sampling functions. Passing SdfField by value copies both arrays into
// per-invocation storage for each inlined texture read on the SPIR-V target.
ParameterBlock<SdfField> gField;

#if GPIS_NATIVE_GRID
uint spatialNodeIndex(int3 node)
{
    int3 size = gField.mountainCells + 1;
    return uint(node.x + size.x * (node.y + size.y * node.z));
}
#endif

#if GPIS_SPATIAL_FIT
SpatialPrecision loadSpatialPrecision(int3 node, bool secondComponent = false)
{
#if GPIS_MIXTURE
    if (secondComponent) return gField.secondPrecision[spatialNodeIndex(node)];
#endif
    return gField.spatialPrecision[spatialNodeIndex(node)];
}

#if GPIS_GRADIENT_MOMENTS
// Fetch the full matrix only at a root. The ray traversal still interpolates
// only the eight scalar projections per kernel, so no matrix is live across its knots.
SpatialPrecision spatialHitPrecision(int3 cell, float3 f, bool secondComponent)
{
    SpatialPrecision result = {};
    [unroll] for (int j = 0; j < 8; ++j)
    {
        int3 offset = int3(j & 1, (j >> 1) & 1, j >> 2);
        float3 w = lerp(1.f - f, f, float3(offset));
        float weight = w.x * w.y * w.z;
        SpatialPrecision q = loadSpatialPrecision(cell + offset, secondComponent);
#if GPIS_KERNEL_PAIR
        // Condition the total gradient on the derivative of the summed
        // polynomial. The two independent components each carry sigma^2 / 2.
        SpatialPrecision q2 = gField.secondPrecision[spatialNodeIndex(cell + offset)];
        q.diagonal = .5f * (q.diagonal + q2.diagonal);
        q.offDiagonal = .5f * (q.offDiagonal + q2.offDiagonal);
#endif
        result.diagonal += weight * q.diagonal;
        result.offDiagonal += weight * q.offDiagonal;
    }
    return result;
}

float spatialLengthFromPrecision(float projected, out float derivative)
{
    float2 lengths = gField.spatialEllBounds.yx;
    float2 bounds = 1.f / (lengths * lengths);
    float q = clamp(projected, bounds.x, bounds.y);
    float ell = rsqrt(q);
    // Use the interior one-sided derivative at the endpoints of the valid range.
    derivative = q == projected && bounds.x < bounds.y ? -0.5f * ell * ell * ell : 0.f;
    return ell;
}
#endif

float projectSpatialPrecision(SpatialPrecision q, float3 direction)
{
    return dot(q.diagonal.xyz, direction * direction)
         + 2.f * dot(q.offDiagonal.xyz, direction.xxy * direction.yzz);
}

float spatialRayPrecision(int3 node, float3 direction)
{
    return projectSpatialPrecision(loadSpatialPrecision(node), direction);
}

float spatialRayLength(int3 node, float3 direction)
{
    float projected = spatialRayPrecision(node, direction);
    float2 limits = gField.spatialEllBounds;
    return clamp(rsqrt(max(projected, 1.f / (limits.y * limits.y))), limits.x, limits.y);
}
#endif

int3 clipCellCount(int level = 0)
{
#if GPIS_TABULATED
    return gField.objectCells[level].xyz;
#elif GPIS_NATIVE_GRID
    return gField.mountainCells;
#else
    return int3(gField.clipResolution - 1);
#endif
}

ClipNodeValue clipNode(int level, int3 node, bool secondComponent = false)
{
#if GPIS_TABULATED
    int3 s = node & gField.sigmaMask[level].xyz;
    int3 l = node & gField.ellMask[level].xyz;
    float3 values = level == 0 ? float3(gField.mean0[node], gField.sigma0[s], gField.ell0[l])
                               : float3(gField.mean1[node], gField.sigma1[s], gField.ell1[l]);
    return float4(values, 0.f);
#elif GPIS_NATIVE_GRID
#if GPIS_MIXTURE
    // Native grids have no clip transitions. Select before interpolation and
    // sign tests, using the same component as the projected and hit precisions.
    if (secondComponent)
    {
        float2 secondParams = gField.mountainParameters;
        if (gField.mountainFitted != 0u)
            secondParams = float2(gField.secondSigma.Load(int4(node, 0)), gField.mountainEll.Load(int4(node, 0)));
        return float4(gField.secondMean.Load(int4(node, 0)), secondParams, 0.f);
    }
#endif
    float mean = gField.mountainMean.Load(int4(node, 0));
    float2 parameters = gField.mountainParameters;
    if (gField.mountainFitted != 0u)
        parameters = float2(gField.mountainSigma.Load(int4(node, 0)), gField.mountainEll.Load(int4(node, 0)));
#if GPIS_BAKED_CLOUD
    // Fixed-prior cloud levels reserve 5 * fineSigma for exact vacuum.
    // Fitted levels encode vacuum directly in their amplitude field.
    else if (mean >= 5.f * parameters.x)
        parameters.x = 0.f;
#endif
#if GPIS_FIXED_CLOUD_PAIR
    return float4(mean, parameters, gField.cloudAngle.Load(int4(node, 0)));
#elif GPIS_SIGNED_PHASE
    return float4(mean, parameters, gField.signedPhase.Load(int4(node, 0)));
#else
    return float4(mean, parameters, float(GPIS_BAKED_CLOUD));
#endif
#else
    int3 address = node + gField.clipOffsets[level].xyz;
    address -= int3(address >= gField.clipResolution) * gField.clipResolution;
    address.z += level * gField.clipResolution;
    return gField.clipValues.Load(int4(address, 0));
#endif
}

#if !GPIS_UNIFIED_FIELD
SdfCell rawClipCell(int level, int3 i)
{
    SdfCell cell;
    cell.z0 = float4(clipNode(level, i), clipNode(level, i + int3(1, 0, 0)),
                     clipNode(level, i + int3(0, 1, 0)), clipNode(level, i + int3(1, 1, 0)));
    cell.z1 = float4(clipNode(level, i + int3(0, 0, 1)), clipNode(level, i + int3(1, 0, 1)),
                     clipNode(level, i + int3(0, 1, 1)), clipNode(level, i + 1));
    return cell;
}
#endif

ClipNodeValue clipTransitionNode(int level, int3 node, int3 parentOffset)
{
    if (all(node > 0) && all(node < gField.clipResolution - 1))
        return clipNode(level, node);

    // Facing the coarse region, the four children of a coarse face must
    // reproduce its bilinear interpolation. Sample the parent at these
    // nodes before interpolating the fine cell; its ray restriction stays cubic.
    // Origins are parent-aligned and the fine box has a one-parent-cell inset.
    int3 i = parentOffset + (node >> 1);
    int3 odd = node & 1;
    ClipNodeValue first = clipNode(level + 1, i);
    if (all(odd == 0)) return first;
    int3 axis = odd.x != 0 ? int3(1, 0, 0) : (odd.y != 0 ? int3(0, 1, 0) : int3(0, 0, 1));
    ClipNodeValue row = 0.5f * (first + clipNode(level + 1, i + axis));
    if (all(odd == axis)) return row;
    return 0.5f * (row + 0.5f * (clipNode(level + 1, i + odd - axis) + clipNode(level + 1, i + odd)));
}

#if !GPIS_UNIFIED_FIELD
SdfCell loadClipCell(int level, int3 i)
{
    if (level == gField.clipCount - 1 || (all(i > 0) && all(i < gField.clipResolution - 2)))
        return rawClipCell(level, i);
    int3 parentOffset = int3(round((gField.clipLevels[level].xyz - gField.clipLevels[level + 1].xyz) / gField.clipLevels[level + 1].w));
    SdfCell cell;
    cell.z0 = float4(clipTransitionNode(level, i, parentOffset), clipTransitionNode(level, i + int3(1, 0, 0), parentOffset),
                     clipTransitionNode(level, i + int3(0, 1, 0), parentOffset), clipTransitionNode(level, i + int3(1, 1, 0), parentOffset));
    cell.z1 = float4(clipTransitionNode(level, i + int3(0, 0, 1), parentOffset), clipTransitionNode(level, i + int3(1, 0, 1), parentOffset),
                     clipTransitionNode(level, i + int3(0, 1, 1), parentOffset), clipTransitionNode(level, i + 1, parentOffset));
    return cell;
}
#endif
#else
uniform SdfField gField;
#endif

#if GPIS_BAKED_MATERIAL
struct SdfMaterialHit
{
    float3 indexPoint;
    float mean;
    float3 meanGradient; // World derivative of the rendered mean before normalization.
    float3 residualGradient;
#ifdef GPIS_JOINT
    float longValue;
    float3 longGradient;
#endif
#ifdef GPIS_WEAVE
    float foldSlope; // dG_long/dx, in world units, before normalizing the normal.
#endif
#if GPIS_TABULATED
    int objectIndex;
    float localEll;
#ifdef GPIS_MIRROR_NEE
    float3 gradientDrift;  // Before projecting out the axial drift.
    float axialSlope;     // Derivative of the actual cubic at the hit.
    float transverseSD;   // Per-axis SD used for this hit's Gaussian pair.
#endif
#endif
};

#ifdef GPIS_WEAVE
#include "LenticularWeave.slang"
#endif
#ifdef GPIS_JOINT
#include "JointMaterial.slang"
#endif

#if GPIS_TABULATED
// Adapted from Tungsten's SdfFunctions.cpp and GPFunctions.cpp, for the two
// statue materials. Evaluate at the world-space hit, independent of the noise lattice.
// Copyright (c) 2014 Benedikt Bitterli <benedikt.bitterli (at) gmail (dot) com>
//
// This software is provided 'as-is', without any express or implied warranty.
// In no event will the authors be held liable for any damages arising from
// the use of this software.
//
// Permission is granted to anyone to use this software for any purpose,
// including commercial applications, and to alter it and redistribute
// it freely, subject to the following restrictions:
//
//    1. The origin of this software must not be misrepresented; you
//       must not claim that you wrote the original software. If you
//       use this software in a product, an acknowledgment in the
//       product documentation would be appreciated but is not required.
//    2. Altered source versions must be plainly marked as such, and
//       must not be misrepresented as being the original software.
//    3. This notice may not be removed or altered from any source
//       distribution.
float statueSurflet(float3 cell, float3 offset)
{
    float j = 4096.f * sin(dot(cell, float3(17.f, 59.4f, 15.f)));
    float3 gradient = frac(j * float3(64.f, 8.f, 512.f)) - .5f;
    float w = max(0.f, .6f - dot(offset, offset));
    return w * w * w * w * dot(gradient, offset);
}

float statueSimplex(float3 p)
{
    float3 cell = floor(p + dot(p, float3(.3333333f)));
    float3 d = p - cell + dot(cell, float3(.1666667f));
    float3 order = step(d.yzx, d);
    float3 a = order * (1.f - order.zxy);
    float3 b = 1.f - order.zxy * (1.f - order);
    return 52.f * (statueSurflet(cell, d) +
                   statueSurflet(cell + a, d - a + .1666667f) +
                   statueSurflet(cell + b, d - b + .3333334f) +
                   statueSurflet(cell + 1.f, d - .4999999f));
}

float statueFbm(float3 p)
{
    p *= 5.f;
    float sum = statueSimplex(p);
    float gain = .65f;
    p *= .5f;
    [loop] for (int octave = 0; octave < 10; ++octave)
    {
        sum += gain * statueSimplex(p);
        p *= 2.1042f;
        gain *= .65f;
    }
    return .5f + .25f * sum;
}

float3 tabulatedGroundColor(float3 origin, float3 albedo)
{
    if (gField.objectCount == 2u)
    {
        bool chess = gField.objectCells[0].w == 0;
        float2 uv = chess ? origin.xz / .1725f : origin.xz / float2(.502f, .2f);
        int2 tile = int2(floor(uv));
        float light = float((tile.x + tile.y) & 1);
        if (chess && all(abs(origin.xz) < .80375f))
            albedo = any(abs(uv) > 4.f) ? float3(.14f, .062f, .027f)
                                        : lerp(float3(.08f, .04f, .02f), float3(.78f, .65f, .51f), light);
        else if (!chess) albedo = lerp(.2f, .8f, light);
    }
    return albedo;
}

float3 sdfHitAlbedo(SdfMaterialHit hit, bool useParameters, uint flightSeed, inout float2 rm)
{
    int id = hit.objectIndex;
    int material = gField.objectCells[id].w;
    float4 tint = gField.objectColor[id];
    if (useParameters) rm = float2(tint.w, gField.objectParams[id].y);
#ifdef GPIS_WEAVE
    return weaveAlbedo(hit);
#elif defined(GPIS_JOINT)
    return jointAlbedo(hit, flightSeed);
#else
    // The original cup uses two mirror phases separated by the same variance
    // threshold as its two length scales. Classify the interpolated length.
    if (material == 1 && hit.localEll >= .5f * (gField.objectParams[id].x + gField.objectParams[id].z))
        return float3(1.f);
    float4 layout = gField.clipLevels[id];
    float3 world = layout.xyz + hit.indexPoint * layout.w;
    if (material == 2)
    {
        float3 p = .3f * world;
        float a = statueFbm(p + statueFbm(p + statueFbm(p)));
        return saturate(.2f * (sqrt(max(0.f, 1.2f * a) * float3(1.9f, .7f, .25f)) - .35f));
    }
    if (material == 3)
    {
        float3 p = 2.f * world;
        float a = statueFbm(p + .4f * statueFbm(.1f * p)) + .1f * statueFbm(25.f * p);
        return tint.rgb * lerp(float3(.278f, .212f, .141f), float3(1.f), smoothstep(.4f, .6f, a));
    }
    return tint.rgb;
#endif
}
#else
struct SdfMaterial
{
    StructuredBuffer<uint4> entries;
    StructuredBuffer<float4> records;
    uint hashMask;
    int resolution, layerAxis;
    uint noiseOffset;
    uint pbrOffset;
};
ParameterBlock<SdfMaterial> gSdfMaterial;

uint sdfMaterialRecordAt(int3 cell)
{
    uint3 p = uint3(cell);
    uint slot = ((p.x * 73856093u) ^ (p.y * 19349663u) ^ (p.z * 83492791u)) & gSdfMaterial.hashMask;
    [loop] for (;;)
    {
        uint4 entry = gSdfMaterial.entries[slot];
        if (entry.w == 0 || all(entry.xyz == p)) return entry.w;
        slot = (slot + 1u) & gSdfMaterial.hashMask;
    }
    return 0;
}

float3 sdfHitAlbedo(SdfMaterialHit hit, bool coupled, uint flightSeed, inout float2 rm)
{
#if GPIS_SDF_LOD
    float3 nodeToCell = float(gSdfMaterial.resolution) / float3(gField.mountainCells);
#else
    float3 nodeToCell = float(gSdfMaterial.resolution) / float3(gField.indexMax);
#endif
    float3 p = hit.indexPoint * nodeToCell;
    int upper = gSdfMaterial.resolution - 1;
    int3 cell = clamp(int3(floor(p)), 0, upper);
    uint record = sdfMaterialRecordAt(cell);
    if (record == 0)
    {
        // Random zero crossings can leave the sampled surface cells. Search near the projection on the coarse mean.
        float n2 = dot(hit.meanGradient, hit.meanGradient);
        float3 projected = p;
        if (n2 > 1.e-12f)
        {
            float3 step = (-hit.mean / n2) * hit.meanGradient;
#if GPIS_SDF_LOD
            projected += nodeToCell * (step / gField.clipLevels[0].w);
#else
            projected += nodeToCell * gField.worldToIndexDir(step);
#endif
        }
        projected = clamp(projected, 0.f, float(gSdfMaterial.resolution));
        int3 center = clamp(int3(floor(projected)), 0, upper);
        float bestDistance2 = 1.e30f;
        int3 lo = max(center - 1, 0), hi = min(center + 1, upper);
        [loop] for (int z = lo.z; z <= hi.z; ++z)
        [loop] for (int y = lo.y; y <= hi.y; ++y)
        [loop] for (int x = lo.x; x <= hi.x; ++x)
        {
            int3 candidate = int3(x, y, z);
            float3 offset = (float3(candidate) + 0.5f) - projected;
            float d2 = dot(offset, offset);
            if (d2 >= bestDistance2) continue;
            uint i = sdfMaterialRecordAt(candidate);
            if (i != 0) { record = i; cell = candidate; bestDistance2 = d2; }
        }
    }
    bool hasMaps = gSdfMaterial.pbrOffset != 0u;
    uint pbr = record + gSdfMaterial.pbrOffset;
    if (!coupled || record == 0)
    {
        if (hasMaps) rm = gSdfMaterial.records[pbr].xy;
        return gSdfMaterial.records[record].rgb;
    }
    // Intercept, one (c, bx, by, bz) per channel, then one or three RGB position slopes.
    float4 feature = float4(-hit.mean, hit.residualGradient);
    float3 u = gSdfMaterial.records[record + 1].rgb;
    u += float3(dot(gSdfMaterial.records[record + 2], feature),
                dot(gSdfMaterial.records[record + 3], feature),
                dot(gSdfMaterial.records[record + 4], feature));
    int axis = gSdfMaterial.layerAxis;
    float3 local = p - (float3(cell) + 0.5f);
    if (axis == 3)
    {
        u += gSdfMaterial.records[record + 5].rgb * local.x
           + gSdfMaterial.records[record + 6].rgb * local.y
           + gSdfMaterial.records[record + 7].rgb * local.z;
    }
    else if (axis >= 0)
        u += gSdfMaterial.records[record + 5].rgb * local[axis];
    float2 uRM = 0.f;
    if (hasMaps)
    {
        uRM = gSdfMaterial.records[pbr].zw + float2(dot(gSdfMaterial.records[pbr + 1u], feature),
                                                    dot(gSdfMaterial.records[pbr + 2u], feature));
        if (axis == 3)
        {
            float4 xy = gSdfMaterial.records[pbr + 3u];
            uRM += xy.xy * local.x + xy.zw * local.y + gSdfMaterial.records[pbr + 4u].xy * local.z;
        }
        else if (axis >= 0)
            uRM += gSdfMaterial.records[pbr + 3u].xy * local[axis];
    }
#ifndef GPIS_GRID_ONLY
    // A flight shades a single hit. Only the residual's marginal at this
    // position is needed. Keep this stream separate from geometry and BSDF draws.
    if (gSdfMaterial.noiseOffset != 0u)
    {
        uint row = record + gSdfMaterial.noiseOffset;
        float4 d = gSdfMaterial.records[row];      // L00, L11, L22, L33
        float4 l = gSdfMaterial.records[row + 1u]; // L10, L20, L21, L43
        if (hasMaps || any(d.xyz != 0.f) || any(l.xyz != 0.f))
        {
            uint noiseSeed = latticeHash(flightSeed ^ 0x35d0a7c9u);
            float2 z23 = latticeGaussianPair(1, noiseSeed);
            float3 z = float3(latticeGaussianPair(0, noiseSeed), z23.x);
            u += d.xyz * z + float3(0.f, l.x * z.x, dot(l.yz, z.xy));
            if (hasMaps)
            {
                // Reuse z0..z2 to preserve cross-channel covariance with base color.
                float4 r = gSdfMaterial.records[row + 2u]; // L30, L31, L32, L44
                float3 m = gSdfMaterial.records[row + 3u].xyz;
                uRM += float2(dot(r.xyz, z) + d.w * z23.y,
                              dot(m, z) + l.w * z23.y + r.w * latticeGaussianPair(2, noiseSeed).x);
            }
        }
    }
#endif
    if (hasMaps) rm = 1.f / (1.f + exp(-clamp(uRM, -80.f, 80.f)));
    return 1.f / (1.f + exp(-clamp(u, -80.f, 80.f)));
}
#endif
#endif
