// Padding cubes at the edge of the static band can have absent stencil
// sites. Use the generation path's guarded lookup for those unused sites.
#define FCC_GENERATING 1
#include "FCCRefine.slang"
#include "FCCPieceCache.slang"

StructuredBuffer<float> gFccCache;
StructuredBuffer<uint4> gFccPageLayouts;
StructuredBuffer<uint4> gCubes;
RWStructuredBuffer<FCCPackedPiece> gPieces;
uniform uint gCubeCount;

#ifdef RC_FCC_PIECE_BOUNDS
#include "FCCPieceBounds.slang"
RWStructuredBuffer<float2> gBounds;
groupshared float2 sRange[5][32];
[numthreads(32, 1, 5)]
#else
[numthreads(128, 1, 1)]
#endif
void main(uint3 tid : SV_DispatchThreadID, uint3 lane : SV_GroupThreadID)
{
    // Padded lanes must reach the group barrier when reducing ranges.
    uint4 cube = gCubes[min(tid.x, gCubeCount - 1u)];
    int3 base = int3(cube.xyz) - 1;
    int odd = (base.x + base.y + base.z) & 1;
    base += odd;
    int orient = 1 - 2*odd;
    uint4 layout = gFccPageLayouts[cube.w];
    // All lanes in a wave assemble the same region.
    int region = int(tid.z);
    float w[16];
    [unroll] for (int i = 0; i < 16; ++i)
        w[i] = gFccCache[fccPackedIndex(base + fccOffset(region, i) * orient, layout)];
    if (tid.x < gCubeCount)
        gPieces[tid.x * 5u + tid.z] = fccPackPiece(fccAssemble(region, w));
#ifdef RC_FCC_PIECE_BOUNDS
    float2 bounds = fccBernsteinRange(region, w);
    sRange[lane.z][lane.x] = float2(bounds.x, -bounds.y);
    GroupMemoryBarrierWithGroupSync();
    if (lane.z == 0u && tid.x < gCubeCount)
    {
        float2 united = sRange[0][lane.x];
        [unroll] for (uint k = 1u; k < 5u; ++k) united = min(united, sRange[k][lane.x]);
        gBounds[tid.x] = float2(united.x, -united.y);
    }
#endif
}
