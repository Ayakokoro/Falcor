#define GPIS_GRADIENT_MOMENTS 1
#include "RenderPasses/LatticeGPIS/LatticeNoise.slang"

cbuffer CB
{
    float3 gAxis;
    float gAxialSlope;
    float3 gBaseGradient;
    float gVariance;
    float3 gDiagonal;
    float3 gOffDiagonal;
};

RWStructuredBuffer<float4> result;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    // The first four inputs integrate the first two moments of any affine map of z exactly.
    float2 z = id.x < 4u ? float2((id.x & 1u) != 0u ? 1.f : -1.f, (id.x & 2u) != 0u ? 1.f : -1.f)
                         : latticeGaussianPair(int(id.x), 0xd37ab19cu);
    float3 g = latticeConditionedGradient(gAxis, gBaseGradient, gAxialSlope, gVariance, gDiagonal, gOffDiagonal, z);
    result[id.x] = float4(g, dot(gAxis, g));
}
