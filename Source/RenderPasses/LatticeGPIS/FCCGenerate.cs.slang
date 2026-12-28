#include "ReCacheCommon.slang"
#define FCC_GENERATING 1
#include "FCCNoise.slang"

uniform uint4 gFccLayout;
uniform uint gFccObject, gFccSeed, gFccRow;
RWStructuredBuffer<float> gFccOutput;
#ifdef RC_FCC_MULTILEVEL
uniform uint gFccLevel;
uniform uint4 gFccParentLayout;
#ifdef RC_FCC_SPARSE
StructuredBuffer<uint> gFccWork;
uniform uint gFccFirstPage, gFccCount;
#else
StructuredBuffer<float> gFccParent;
#endif
#endif

[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint4 n = gFccLayout;
    uint index = tid.y * gFccRow + tid.x;
#ifdef RC_FCC_SPARSE
    if (tid.x >= gFccRow || index >= gFccCount) return;
    if (index == 0 && gFccFirstPage == 0) gFccOutput[0] = 0.f;
    uint page = gFccWork[gFccFirstPage + index / kFccSlots];
    uint yz = page / n.x;
    uint3 offset = uint3(page % n.x, yz % n.y, yz / n.y) * kFccSide;
    uint lane = index % kFccSlots;
    uint y = (lane * 2 / kFccSide) % kFccSide;
    uint z = lane * 2 / (kFccSide * kFccSide);
    uint x = (lane * 2) % kFccSide + ((y + z) & 1u);
    int3 site = int3(offset + uint3(x, y, z)) - 2;
    float value = fccSiteCoefficient(site, gFccObject, gFccSeed, gFccLevel);
    if (gFccParentLayout.x != 0)
        value += fccCoarseValue(site, gFccParentLayout, gFccOutput);
    gFccOutput[1u + gFccFirstPage * kFccSlots + index] = value;
#else
    if (tid.x >= gFccRow || index >= n.x * n.y * n.z) return;
    uint yz = index / n.x;
    uint z = yz / n.y;
    uint y = yz - z * n.y;
    uint x = 2u * (index - yz * n.x) + ((y + z) & 1u);
    int3 site = int3(x, y, z) - 2;
#ifdef RC_FCC_MULTILEVEL
    float value = fccSiteCoefficient(site, gFccObject, gFccSeed, gFccLevel);
    if (gFccParentLayout.x != 0)
        value += fccCoarseValue(site, gFccParentLayout, gFccParent);
    gFccOutput[n.w + index] = value;
#else
    gFccOutput[n.w + index] = fccSiteCoefficient(site, gFccObject, gFccSeed, 0);
#endif
#endif
}
