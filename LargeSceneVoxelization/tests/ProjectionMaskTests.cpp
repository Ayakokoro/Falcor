// Standalone Embree study test. Compile with LSV_MASK_BVH and LSV_MASK_PROJECTION.
#include "VisibilityMaskBake.h"
#include <iostream>

static Polygon quad(float a, float b, float z) {
    Polygon p{};
    p.add(float3(a, a, z)); p.add(float3(b, a, z));
    p.add(float3(b, b, z)); p.add(float3(a, b, z));
    p.normal = float3(0, 0, 1);
    return p;
}

int main() {
    using namespace VisibilityMaskBake;
    const float3 z(0, 0, 1);
    const auto slot = VisibleNormalIndex8(z);
    VisibleABSDF material{};
    material.lobes[slot].normal = z;
    material.lobes[slot].weight = 1.f;
    PolygonRange range;
    range.init(int3(0));
    range.count = 2;
    // Exactly one +Z texel above a larger plate with a different shading group.
    // Reversing the depth sign puts the point under that plate.
    const std::vector<Polygon> polys{quad(.51f, .52f, .75f), quad(.05f, .95f, .68f)};
    std::vector<VisibleABSDFInput> surfaces(2);
    surfaces[0].normal = z;
    surfaces[1].normal = float3(1, 0, 0);
    const std::vector<uint32_t> pairs{0x32, 0x10};
    ProjectionMaps maps;
    maps.rasterize(slot, range, polys, z);
    Stats stats;
    const auto area = bake(material, range, polys, pairs, surfaces, maps, 312, stats);
    const auto& experiment = MaskBVHExperiment::pending;
    const auto& projected = experiment.paired;
    const auto& mixed = experiment.full;
    const auto& sample = experiment.sampling;
    if (sample.pixels != 1 || sample.tested != 1 || sample.repeats != 31 ||
        projected.validLobes() != 1 || std::popcount(sample.areaBits) != 8) return 1;
    for (uint32_t d = 0; d < 16; ++d) {
        const auto dir = VisibilityMask::direction(d);
        if (projected.masks[d] != (dir.z < 0 ? 0u : UINT32_MAX)) return 2;
        const auto expected = (area.masks[d] & sample.areaBits) | (projected.masks[d] & ~sample.areaBits);
        if (mixed.masks[d] != expected) return 3;
    }
    // If the nearest pixel belongs to a different group, do not fill from A.
    maps.rasterize(slot, range, polys, z);
    bake(material, range, polys, {0x10, 0x10}, surfaces, maps, 312, stats);
    if (experiment.sampling.empty != 1 || projected.validLobes() || mixed.validLobes()) return 4;
    std::cout << "Projection mask tests passed.\n";
}
