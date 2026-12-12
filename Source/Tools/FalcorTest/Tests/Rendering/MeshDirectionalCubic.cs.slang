#define GPIS_MESH_CLIPMAP 1
#define GPIS_SDF_LOD 1
#define GPIS_UNIFIED_FIELD 1
#define GPIS_SPATIAL_FIT 1
#include "RenderPasses/LatticeGPIS/SdfField.slang"
#include "RenderPasses/LatticeGPIS/Intersection.slang"
static const uint kGPISGroupWidth = 8;
#include "RenderPasses/LatticeGPIS/UnifiedGPIS.slang"

RWStructuredBuffer<float4> result;

// A non-axis-aligned segment with a varying tensor and a nonzero xyz term.
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float3 a = float3(.1f, .8f, .25f);
    float3 b = float3(.9f, .2f, .75f);
    ClipRayGrid grid = {};
    grid.voxelWidth = 1.f;
    grid.indexDir = normalize(b - a);
    UnifiedFieldCell cell = loadUnifiedCell(grid);
    UnifiedFieldSample left = cell.evaluate(a);
    UnifiedFieldSample right = cell.evaluate(b);
    float4 dl = left.rayDerivative(b - a);
    float4 dr = right.rayDerivative(b - a);
    float u = float(id.x) / 7.f;
    UnifiedFieldSample mid = cell.evaluate(lerp(a, b, u));
    float4 dm = mid.rayDerivative(b - a);
    float3 errors;
    [unroll] for (int k = 0; k < 3; ++k)
    {
        float4 poly = latticeHermite(float2(left.value[k], dl[k]), float2(right.value[k], dr[k]));
        float2 diff = abs(latticePolynomialJet(poly, u) - float2(mid.value[k], dm[k]));
        errors[k] = max(diff.x, diff.y);
    }
    result[id.x] = float4(errors, cell.nodes[id.x].z);
}
