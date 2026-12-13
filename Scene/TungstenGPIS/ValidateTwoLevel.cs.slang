// Exercise the production shader helpers independently of scene transport.
#include "RenderPasses/LatticeGPIS/SdfField.slang"
#include "RenderPasses/LatticeGPIS/Intersection.slang"

struct TestParameters
{
    float gLatticeSpacingInEll;
    int gStationaryRadius;
    float2 gStationaryInvVariance;
};
uniform TestParameters CB;
#include "RenderPasses/LatticeGPIS/TwoLevelLattice.slang"

RWStructuredBuffer<float4> errors;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    TwoLevelFlight flight = {};
    flight.seed = latticeHash(id.x);
    flight.level = -1000;
    flight.baseEll = 0.2f;
    LatticeProfile p;
    p.ell = 0.032f * lerp(1.f, 2.5f, float(id.x % 1024) / 1023.f);
    p.sigma = 0.03f;
    p.gradientY = float2(0.17f, (id.x & 1u) == 0u ? 0.24f : -0.37f);
    TwoLevelBlend b = twoLevelBlend(p.ell, flight.baseEll, p.gradientY.y);
    float2 target = float2(-0.014f, 0.6f);
    flight.condition(b, p, target);
    flight.prepare(0.f, b);
    VaryingLatticeSample origin = flight.noiseAt(0.f, p, b);

    // A shared layer must produce the same value from either side of a
    // boundary after a jump. This includes the birth correction if present.
    p.ell = 0.08f;
    float t = 0.053f;
    TwoLevelBlend before = twoLevelBlend(p.ell, flight.baseEll, -1.f);
    TwoLevelBlend after = twoLevelBlend(p.ell, flight.baseEll, 1.f);
    flight.prepare(t, before);
    float left = flight.noiseAt(t, p, before).value;
    flight.prepare(t, after);
    float right = flight.noiseAt(t, p, after).value;

    // The width returns to its starting value after crossing an interior
    // boundary twice. Test both upper and lower exits.
    LatticeProfile a = p, c = p;
    bool top = (id.x & 1u) == 0u;
    a.ell = c.ell = top ? 2.f : 1.5f;
    a.gradientY.y = top ? 3.f : -3.f;
    c.gradientY.y = -a.gradientY.y;
    float2 cut = twoLevelScaleCut(a, c, 1.f, float2(1.f, 2.5f), false);
    float root = 0.5f * (1.f - sqrt(1.f / 3.f));
    a.ell = asfloat(asuint(1.f) - 1u);
    a.gradientY.y = 0.f;
    float plateau = twoLevelScaleCut(a, a, 1.f, float2(1.f, 2.5f), true).x;
    // A one-ULP excursion outside the selected pair must not restart a
    // nearly constant ray segment. Keep the real interior crossing above.
    uint edge = asuint(top ? 2.5f : 1.f);
    a.ell = asfloat(top ? edge - 1u : edge + 1u);
    c.ell = asfloat(top ? edge + 1u : edge - 1u);
    c.gradientY.y = 0.f;
    float rounded = twoLevelScaleCut(a, c, 1.f, float2(1.f, 2.5f), false).x;
    errors[id.x] = float4(origin.value - target.x, origin.slope - target.y, left - right,
                          max(abs(cut.x - root), max(abs(plateau - 1.f), abs(rounded - 1.f))));
}
