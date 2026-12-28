// The filter operates on FCC sites in the object's coordinate system.
// A path is keyed once. All bounces, shadows and neighbouring pieces then
// agree at the same site, regardless of traversal order.
#include "FCCRefine.slang"

uniform float2 gFccPitch;
#if defined(RC_FCC_MULTILEVEL) || defined(RC_FCC_SPARSE)
#if !defined(FCC_GENERATING) && !defined(RC_FCC_CACHED)
uniform uint2 gFccLevels;
#endif
// For a pitch doubling, shift the next origin by one current pitch.
// The four diagonal plane families then stay nested as well as the axes.
float3 fccOrigin(uint id, float pitch)
{
    return float3(pitch - gFccPitch[id], 0.f, 0.f);
}
#endif
float fccPitch(uint id) { return gFccPitch[id]; }

#ifdef RC_FCC_CACHED
StructuredBuffer<float> gFccCache;
#ifdef RC_FCC_SPARSE
uniform uint4 gFccTileDims[2];
uniform float2 gFccTileWidths;
uniform uint2 gFccFirstLayout;
StructuredBuffer<int> gFccTileMap;
StructuredBuffer<uint4> gFccPageLayouts;
#ifdef RC_FCC_PIECES
#include "FCCPieceCache.slang"
StructuredBuffer<uint4> gFccCubeLayouts;
StructuredBuffer<uint> gFccCubeMap;
StructuredBuffer<FCCPackedPiece> gFccPieces;
#endif

float fccTileWidth(uint id) { return gFccTileWidths[id]; }

int fccTileLevel(uint id, int3 tile)
{
    uint4 dims = gFccTileDims[id];
    return gFccTileMap[dims.w + uint(tile.x) + dims.x * (uint(tile.y) + dims.y * uint(tile.z))];
}
#else
uniform uint4 gFccDims[2];

float fccCoefficient(int3 site, uint id, uint fieldSeed)
{
    return gFccCache[fccPackedIndex(site, gFccDims[id])];
}
#endif
#else
StructuredBuffer<float4> gFccTaps;
uniform uint gFccTapCount;

float fccNormal(int3 p, uint key)
{
    uint h = latticeHash(key ^ asuint(p.x));
    h = latticeHash(h ^ asuint(p.y));
    h = latticeHash(h ^ asuint(p.z));
    uint2 bits = uint2(latticeHash(h ^ 0x9e3779b9u), latticeHash(h ^ 0xbb67ae85u));
    float2 u = (float2(bits >> 9) + .5f) / 8388608.f;
    return sqrt(-2.f * log(u.x)) * cos(6.28318530718f * u.y);
}

float fccSiteCoefficient(int3 site, uint id, uint fieldSeed, uint level)
{
#ifdef RC_FCC_MULTILEVEL
    float factor = exp2(float(level));
    float pitch = fccPitch(id) * factor;
    float3 p = fccOrigin(id, pitch) + float3(site) * pitch;
    float2 params = rcParametersLocal(p, id);
    float4 bounds = gField.objectParams[id];
    float ell = clamp(params.y, bounds.x, bounds.z);
    float gain = params.x * fccLevelWeight(ell, bounds.x * factor);
    if (gain == 0.f) return 0.f;
    // The same level is replayed on both sides of a scale boundary.
    // Preserve the old random stream at level 0.
    fieldSeed ^= level * 0x9e3779b9u;
#endif
    uint key = latticeHash(fieldSeed ^ ((id + 1u) * 0xa511e9b3u));
    float sum = 0.f;
    [loop] for (uint i = 0; i < gFccTapCount; ++i)
    {
        float4 tap = gFccTaps[i];
        sum += tap.w * fccNormal(site + int3(tap.xyz), key);
    }
#ifdef RC_FCC_MULTILEVEL
    return gain * sum;
#else
    return rcParametersLocal(float3(site) * fccPitch(id), id).x * sum;
#endif
}
#endif

#ifndef FCC_GENERATING
#include "FCCBasis.slang"

// Per-ray reuse for Direct. The sorted support is a subset of the 32 even
// sites in a 4^3 box. In that box the parity determines the low bit of z.
struct FCCStencil
{
    int3 base;
    int orient;
    uint mask;
    float w[16];
};

uint fccBit(int3 q)
{
    return 1u << uint(8 * q.x + 2 * q.y + (q.z >> 1));
}

#if defined(RC_FCC_MULTILEVEL) || defined(RC_FCC_SPARSE)
FCCPiece fccPieceAtLevel(float3 local, uint id, uint fieldSeed, uint level, inout FCCStencil prev,
                         out float3 anchor, out float scale)
{
    float pitch = fccPitch(id) * exp2(float(level));
    float3 origin = fccOrigin(id, pitch);
#else
FCCPiece fccPieceAt(float3 local, uint id, uint fieldSeed, inout FCCStencil prev,
                    out float3 anchor, out float scale)
{
    uint level = 0;
    float pitch = fccPitch(id);
    float3 origin = 0.f;
#endif
    float3 q = (local - origin) / pitch;
    int3 base = int3(floor(q));
    // Reflect odd cubes into the even reference cube, including the gradient.
    int odd = (base.x + base.y + base.z) & 1;
    int orient = 1 - 2 * odd;
    base += odd;
    anchor = origin + float3(base) * pitch;
    scale = float(orient) / pitch;
    int region = fccRegion((q - float3(base)) * float(orient));
#ifdef RC_FCC_PIECES
    uint4 grid = gFccCubeLayouts[gFccFirstLayout[id] + level];
    uint3 cell = uint3(base - odd + 1);
    uint cube = gFccCubeMap[grid.w + cell.x + grid.x * (cell.y + grid.y * cell.z)];
    return fccUnpackPiece(gFccPieces[(cube - 1u) * 5u + uint(region)]);
#else
    float w[16];
#ifdef RC_FCC_SPARSE
    uint4 layout = gFccPageLayouts[gFccFirstLayout[id] + level];
    [unroll] for (int i = 0; i < 16; ++i)
        w[i] = gFccCache[fccPackedIndex(base + fccOffset(region, i) * orient, layout)];
#elif defined(RC_FCC_CACHED)
    [loop] for (int i = 0; i < 16; ++i)
        w[i] = fccCoefficient(base + fccOffset(region, i) * orient, id, fieldSeed);
#else
    uint mask = 0, missing = 0;
    [loop] for (int i = 0; i < 16; ++i)
    {
        int3 offset = fccOffset(region, i);
        mask |= fccBit(offset + 1);
        int3 q = (base + offset * orient - prev.base) * prev.orient + 1;
        uint bit = fccBit(clamp(q, int3(0), int3(3)));
        if (all(uint3(q) < 4u) && (prev.mask & bit) != 0u)
            w[i] = prev.w[countbits(prev.mask & (bit - 1u))];
        else
            missing |= 1u << uint(i);
    }
    // Keep outstanding convolutions together even if different lanes
    // entered the new tetrahedron through different faces.
    [loop] while (missing != 0u)
    {
        int j = firstbitlow(missing);
        w[j] = fccSiteCoefficient(base + fccOffset(region, j) * orient, id, fieldSeed, level);
        missing &= missing - 1u;
    }
    prev.mask = mask;
    prev.base = base;
    prev.orient = orient;
    [unroll] for (int k = 0; k < 16; ++k) prev.w[k] = w[k];
#endif
    return fccAssemble(region, w);
#endif
}
#endif
