#include "VisibilityMaskBake.h"
#include "VisibilityMaskFile.h"
#include "VisibleMaterialBake.h"
#include "VoxelData.h"
#include "GridData.h"
#include <iostream>
#include <cstring>

namespace {
constexpr uint32_t res = VisibilityMask::Resolution;
constexpr uint32_t center00 = (res/2 - 1) * (res+1);
// Positive-Z diagonal views, chosen to keep the wall's projected XY slope at +/-1.
constexpr uint32_t leftView = res == 4 ? 5 : 18;
constexpr uint32_t rightView = res == 4 ? 6 : 21;
constexpr uint32_t openView = res == 4 ? 10 : 45;
static_assert(sizeof(VoxelData) == 176 && sizeof(GridData) == 56);
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<typename F> void requireThrows(F&& f, const char* message) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    require(threw, message);
}

Polygon quad(float x0, float y0, float x1, float y1, float z, float slope = 0) {
    Polygon p{};
    p.add(float3(x0, y0, z + slope * (x0 - 0.5f)));
    p.add(float3(x1, y0, z + slope * (x1 - 0.5f)));
    p.add(float3(x1, y1, z + slope * (x1 - 0.5f)));
    p.add(float3(x0, y1, z + slope * (x0 - 0.5f)));
    p.normal = safeNormalize(float3(-slope, 0, 1));
    return p;
}

VisibleABSDF oneLobe(const float3& normal = float3(0, 0, 1)) {
    VisibleABSDF result;
    result.init();
    auto& lobe = result.lobes[VisibleNormalIndex8(normal)];
    lobe.normal = normal;
    lobe.weight = 1;
    return result;
}

VisibilityMask::Data bake(const std::vector<Polygon>& polygons, const VisibleABSDF& material,
                          VisibilityMaskBake::Stats& stats, uint32_t seed = 1234) {
    PolygonRange range;
    range.init(int3(0));
    range.count = uint32_t(polygons.size());
    std::vector<uint32_t> pairs;
    for (const auto& polygon : polygons)
        pairs.push_back(VisibleNormalIndex8(polygon.normal) | (VisibleNormalIndex8(-polygon.normal) << 4));
    VisibilityMaskBake::ProjectionMaps scratch;
    return VisibilityMaskBake::bake(material, range, polygons, pairs, scratch, seed, stats);
}

void testQueries() {
    for (uint32_t count = 1; count <= 8; ++count) {
        VisibilityMask::Data test;
        test.metadata = ((1u << count) - 1) * 0x101u;
        for (uint32_t w = 0; w < VisibilityMask::WordCount; ++w) {
            uint32_t all = 0;
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t bits = VisibilityMask::lobeBits(k, count, w);
                require(!(all & bits), "Lobe allocations overlap.");
                all |= bits;
            }
            require(all == UINT32_MAX, "Lobe allocations leave unused bits.");
        }
        // Deliberately unequal visible counts across words. The conditional
        // estimate has to divide the sums, even when a lobe straddles a word.
        for (uint32_t s = 0; s < VisibilityMask::SampleCount; ++s) {
            const uint32_t first = (s / 32) * VisibilityMask::DirectionCount;
            if (s % 3 != 0) test.masks[first+5] |= 1u << (s%32);
            if (s % 5 != 0) test.masks[first+6] |= 1u << (s%32);
        }
        const auto filtered = VisibilityMask::filterPair(test, VisibilityMask::direction(6), VisibilityMask::direction(5));
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t outgoing = 0, joint = 0;
            for (uint32_t s = VisibilityMask::SampleCount * k / count; s < VisibilityMask::SampleCount * (k+1) / count; ++s) {
                outgoing += s % 3 != 0;
                joint += s % 3 != 0 && s % 5 != 0;
            }
            for (const auto q : {VisibilityMask::query(test,k,6,5), filtered.query(k)}) {
                require(q.supported && std::abs(q.outgoingSamples - outgoing) < 1e-4f, "Wrong lobe outgoing count.");
                require(std::abs(q.value - float(joint)/outgoing) < 1e-6f, "Wrong lobe joint ratio.");
            }
        }
    }
    VisibilityMask::Data data;
    data.metadata = (1u << 7) | (1u << 8); // Source lobe 7 -> compact lobe 0.
    data.masks[0] = 0x0000ffffu;
    data.masks[1] = 0xffff0000u;
    data.masks[2] = 0x00ffff00u;
    require(VisibilityMask::query(data, 0, 0, 0).value == 1, "Diagonal visibility must be one.");
    require(VisibilityMask::query(data, 0, 1, 0).value == 0, "Disjoint visible sets must give zero.");
    require(VisibilityMask::query(data, 0, 2, 0).value == 0.5f, "Half overlap must give one half.");
    require(!VisibilityMask::query(data, 0, 0, 3).supported, "Empty view must be unsupported.");
    data.metadata &= 0xffu;
    require(!VisibilityMask::query(data, 0, 0, 0).supported, "Invalid lobe must not be queried.");
    require(!VisibilityMask::query(data, 32, 0, 0).supported, "Out-of-range lobe must be rejected.");
    for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d)
        require(VisibilityMask::directionIndex(VisibilityMask::direction(d)) == d, "Octahedral texel round trip failed.");
    require(VisibilityMask::directionIndex(float3(0)) == VisibilityMask::DirectionCount, "Zero direction accepted.");
    require(VisibilityMask::directionIndex(float3(0, 0, -1)) == VisibilityMask::DirectionCount-1, "Lower octahedral fold mismatch.");
}

void testFilteredQueries() {
    VisibilityMask::Data data;
    data.metadata = 1u | (1u << 8);
    data.masks[center00] = 0xfu;
    for (uint32_t row = res/2; row < res; ++row) data.masks[(row+1)*res-1] = 0xfu;
    const auto view = VisibilityMask::direction(center00);
    for (const float y : {-1e-6f, 0.f, 1e-6f}) {
        // Across the +X seam the visible and hidden halves meet at equal weight.
        const float3 seam(0.5f, y, -0.5f);
        const auto q = VisibilityMask::filterPair(data, seam, view).query(0);
        require(q.supported && std::abs(q.value - 0.5f) < 1e-5f, "Filtered visibility jumped at an octahedral seam.");
        const auto diagonal = VisibilityMask::filterPair(data, seam, seam).query(0);
        require(diagonal.supported && std::abs(diagonal.value - 1.f) < 1e-6f, "Filtering lost diagonal visibility.");
        require(std::abs(diagonal.outgoingSamples - 2.f) < 4e-5f, "Incorrect effective outgoing sample count.");
    }
    // A half-texel displacement from a center must reproduce a weighted
    // intersection; at both centers the original integer query is recovered.
    data.masks[center00+1] = 0x3u;
    const float3 midway(0, -1.f/res, 1.f-1.f/res);
    const auto half = VisibilityMask::filterPair(data, midway, view).query(0);
    require(half.supported && std::abs(half.value - .75f) < 1e-6f, "Weighted conditional visibility is incorrect.");
    const auto center = VisibilityMask::direction(center00+1);
    const auto indexed = VisibilityMask::query(data, 0, center00+1, center00);
    require(std::abs(VisibilityMask::filterPair(data, center, view).query(0).value - indexed.value) < 1e-6f,
            "A filtered texel-center pair differs from the indexed query.");
    const auto invalid = VisibilityMask::filterPair(data, float3(0), view).query(0);
    require(!invalid.supported && invalid.value == 1.f, "Invalid directions did not fall back.");
    data.masks.fill(0);
    const auto zero = VisibilityMask::filterPair(data, center, view).query(0);
    require(!zero.supported && zero.value == 1.f, "Missing outgoing support did not fall back.");
    data.masks[center00+res+1] = 1u;
    const float3 pole(0, 0, 1);
    const auto partial = VisibilityMask::filterPair(data, pole, pole).query(0);
    require(partial.supported && partial.outgoingSamples == .25f && partial.value == 1.f,
            "Subsample outgoing support was rounded away.");
    data.metadata &= 0xffu;
    data.masks.fill(UINT32_MAX);
    require(!VisibilityMask::filterPair(data, center, view).query(0).supported, "Filtering used an invalid compact lobe.");
}

void testLayers() {
    // The small rear sheets remain fully hidden by the large front sheet in
    // all positive-Z bake directions. Extra area must not attenuate it.
    for (uint32_t layers : {1u, 8u, 32u, 256u}) {
        std::vector<Polygon> polygons{quad(0.05f, 0.05f, 0.95f, 0.95f, 0.75f)};
        for (uint32_t i = 1; i < layers; ++i)
            polygons.push_back(quad(0.4f, 0.4f, 0.6f, 0.6f, 0.70f - float(i) * 0.0001f));
        VisibilityMaskBake::Stats stats;
        const auto data = bake(polygons, oneLobe(), stats);
        require(data.validLobes() == 1 && stats.acceptedSamples == VisibilityMask::SampleCount, "Layer bake did not fill its samples.");
        for (uint32_t i = 0; i < VisibilityMask::DirectionCount; ++i) {
            if (VisibilityMask::direction(i).z <= 0) continue;
            for (uint32_t o = 0; o < VisibilityMask::DirectionCount; ++o) {
                if (VisibilityMask::direction(o).z <= 0) continue;
                auto q = VisibilityMask::query(data, 0, i, o);
                require(q.supported && q.value == 1.0f, "Hidden rear layers darken the visible front sheet.");
            }
        }
    }
}

#if defined(LSV_MASK_BVH)
void testThinLayersAndEdges() {
    for (float slope : {0.0f, 0.2f}) {
        std::vector<Polygon> polygons{quad(0.1f, 0.1f, 0.9f, 0.9f, 0.5f, slope),
                                      quad(0.1f, 0.1f, 0.9f, 0.9f, 0.4998f, slope)};
        PolygonRange range;
        range.init(int3(0));
        range.count = 2;
        VisibilityMaskBake::ProjectionMaps maps;
        for (uint32_t d : {center00, center00+1, center00+res, center00+res+1}) {
            maps.rasterize(d, range, polygons, VisibilityMask::direction(d));
            require(!VisibilityMaskBake::visible(maps, d, polygons, float3(0.5f), float3(0.5f, 0.5f, 0.4998f), 1),
                    "Depth reprojection merged two thin layers.");
        }
        polygons.resize(1);
        range.count = 1;
        for (uint32_t d : {center00, center00+1, center00+res, center00+res+1}) {
            maps.rasterize(d, range, polygons, VisibilityMask::direction(d));
            for (uint32_t v = 0; v < polygons[0].count; ++v) {
                require(VisibilityMaskBake::visible(maps, d, polygons, float3(0.5f), polygons[0].vertices[v], 0),
                        "An unoccluded edge became invisible due to an empty depth texel.");
            }
        }
    }
}
#else
void testRayTraversal() {
    // The same clipped geometry in source order, without subtree skips, is
    // the reference for the accelerated queries, including axis-parallel rays.
    const float3 center(2048.5f, 1024.5f, 512.5f);
    std::vector<Polygon> polygons;
    for (int i = 0; i < 37; ++i) {
        const float x = (i * 7 % 13) / 16.f, y = (i * 11 % 13) / 16.f;
        auto p = quad(x, y, x + .1875f, y + .1875f, (i + 1) / 40.f);
        for (uint32_t j = 0; j < p.count; ++j) p.vertices[j] += center - float3(.5f);
        polygons.push_back(p);
    }
    std::vector<MaskRay::Node> tree, flat;
    MaskRay::build(polygons, center, tree);
    for (uint32_t i = 0; i < polygons.size(); ++i) flat.push_back({{}, 1, {}, i});
    require(tree.front().size == polygons.size(), "The BVH root must span the cell.");
    for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d) {
        const MaskRay::Ray ray(VisibilityMask::direction(d));
        for (uint32_t i = 0; i < polygons.size(); ++i) {
            const auto& p = polygons[i];
            const float3 origin = ((p.vertices[0] - center) + (p.vertices[2] - center)) * .5f;
            require(ray.visible(tree, polygons, center, origin, i) == ray.visible(flat, polygons, center, origin, i),
                    "BVH traversal skipped an occluder or changed source polygon identity.");
        }
    }
}

void testSubpixelBlocker() {
    // Viewed along center00 the source and blocker both project between
    // sample centers of a 64x64 depth map. Every ray in that direction hits.
    const auto dir = VisibilityMask::direction(center00);
    const float x = 0.5f + 0.2f * dir.x / dir.z;
    const float y = 0.5f + 0.2f * dir.y / dir.z;
    for (float halfWidth : {0.004f, -0.004f}) {
        // Flip the winding to exercise both sides of the triangle fan.
        std::vector<Polygon> polys{quad(.498f, .498f, .502f, .502f, .5f),
                                   quad(x-halfWidth, y-.004f, x+halfWidth, y+.004f, .7f)};
        if (halfWidth < 0) polys[1].normal.z = -1;
        // Include unrelated faces so the same query must traverse the BVH.
        for (uint32_t i = 0; i < 24; ++i) {
            const float z = .55f + .01f * float(i);
            polys.push_back(quad(.85f, .85f, .86f, .86f, z));
        }
        PolygonRange range;
        range.init(int3(0));
        range.count = uint32_t(polys.size());
        std::vector<uint32_t> pairs(polys.size(), 0x10u);
        pairs[0] = 0x32u; // Only the source contributes samples to the Z lobe.
        VisibilityMaskBake::ProjectionMaps maps;
        VisibilityMaskBake::Stats stats;
        const auto data = VisibilityMaskBake::bake(oneLobe(), range, polys, pairs, maps, 1234, stats);
        require(data.validLobes() == 1 && stats.acceptedSamples == VisibilityMask::SampleCount,
                "A subpixel source with visible front directions was rejected.");
        for (uint32_t w = 0; w < VisibilityMask::WordCount; ++w) {
            const auto offset = w * VisibilityMask::DirectionCount;
            require(data.masks[offset + center00] == 0, "A subpixel blocker leaked light.");
            require(data.masks[offset + center00 + 1] == UINT32_MAX, "A neighboring clear direction was occluded.");
        }
    }
}
#endif

void testOppositeShadows() {
    std::vector<Polygon> polygons{quad(0.1f, 0.45f, 0.9f, 0.55f, 0.1f)};
    Polygon wall{};
    wall.normal = float3(1, 0, 0);
    wall.add(float3(0.5f, 0, 0.1f));
    wall.add(float3(0.5f, 1, 0.1f));
    wall.add(float3(0.5f, 1, 1));
    wall.add(float3(0.5f, 0, 1));
    polygons.push_back(wall);
    VisibilityMaskBake::Stats stats;
    const auto data = bake(polygons, oneLobe(), stats);
    const auto q = VisibilityMask::query(data, 0, leftView, rightView);
    require(q.supported && q.value < 0.15f, "Opposite wall shadows did not produce near-disjoint visible sets.");
    require(VisibilityMask::query(data, 0, leftView, leftView).value == 1, "Occluded geometry broke diagonal visibility.");
    VisibilityMaskBake::Stats repeatedStats;
    const auto repeated = bake(polygons, oneLobe(), repeatedStats);
    require(data.masks == repeated.masks && data.metadata == repeated.metadata, "Repeated bake is not deterministic.");
}

void testSubpixelSource() {
    VisibilityMaskBake::Stats stats;
    const auto data = bake({quad(0.54321f, 0.51234f, 0.543211f, 0.512341f, 0.5f)}, oneLobe(), stats);
#if defined(LSV_MASK_BVH)
    require(data.lobeCount() == 1 && data.validLobes() == 0 && stats.invalidLobes == 1,
            "Unresolved subpixel geometry must invalidate the lobe.");
    for (uint32_t mask : data.masks) require(mask == 0, "Invalid lobe has sample bits.");
    const auto& probe = MaskBVHExperiment::pending;
    require(probe.paired.metadata == data.metadata && probe.paired.masks == data.masks,
            "A paired query cannot add points rejected by the original raster candidate filter.");
    const auto& traced = probe.full;
#else
    const auto& traced = data;
#endif
    require(traced.validLobes() == 1, "All-geometry sampling lost the subpixel quad.");
    for (auto mask : traced.masks) require(mask == UINT32_MAX, "An isolated surface occluded itself.");
}

void testCloseOccluder() {
    // A gap smaller than the raster depth bias. The upper plate occludes
    // every front direction. Give it an independent shading group so only
    // points on the lower plate are sampled in the +Z lobe.
    auto lower = quad(.3f, .3f, .7f, .7f, .5f);
    auto upper = quad(.1f, .1f, .9f, .9f, .500002f);
    // Leave both geometric normals intact for raster depth reprojection.
    // Slots 2/3 represent +Z/-Z; slots 0/1 represent +X/-X.
    PolygonRange range;
    range.init(int3(0));
    range.count = 2;
    VisibilityMaskBake::ProjectionMaps maps;
    VisibilityMaskBake::Stats stats;
    const auto data = VisibilityMaskBake::bake(oneLobe(), range, {lower, upper}, {0x32u, 0x10u},
                                              maps, 1234, stats);
#if defined(LSV_MASK_BVH)
    const auto& probe = MaskBVHExperiment::pending;
    require(data.validLobes() == 1 && probe.paired.metadata == data.metadata,
            "Paired metadata changed when front samples became occluded.");
    for (uint32_t d = 0; d < 16; ++d) {
        if (VisibilityMask::direction(d).z > 0) {
            require(data.masks[d] == UINT32_MAX && probe.paired.masks[d] == 0,
                    "BVH did not resolve the hidden surface on the same raster-accepted points.");
        } else if (VisibilityMask::direction(d).z < 0) {
            require(probe.paired.masks[d] == UINT32_MAX, "Unoccluded back samples were dropped.");
        }
    }
    const auto& traced = probe.full;
#else
    const auto& traced = data;
    require(stats.invalidLobes == 1 && !stats.acceptedSamples, "Incorrect rejection statistics for a hidden lobe.");
#endif
    require(traced.lobeCount() == 1 && !traced.validLobes(), "Rays missed a blocker closer than the raster bias.");
    for (auto mask : traced.masks) require(!mask, "A fully rejected lobe retained samples.");
}

void testAreaMeasure() {
    // Two coplanar patches with areas 0.02 and 0.03. Both are visible from
    // openView. A finite wall shadows only the smaller patch from rightView.
    // Area sampling predicts Q=0.6; uniform polygon sampling predicts 0.5.
    std::vector<Polygon> polygons{quad(0.1f, 0.45f, 0.3f, 0.55f, 0.1f),
                                  quad(0.6f, 0.45f, 0.9f, 0.55f, 0.1f)};
    Polygon wall{};
    wall.normal = float3(1, 0, 0);
    wall.add(float3(0.5f, 0, 0.1f));
    wall.add(float3(0.5f, 0.4f, 0.1f));
    wall.add(float3(0.5f, 0.4f, 1));
    wall.add(float3(0.5f, 0, 1));
    polygons.push_back(wall);
    double mean = 0;
    for (uint32_t seed = 0; seed < 128; ++seed) {
        VisibilityMaskBake::Stats stats;
        const auto data = bake(polygons, oneLobe(), stats, seed);
        const auto q = VisibilityMask::query(data, 0, rightView, openView);
        require(q.supported && q.outgoingSamples == VisibilityMask::SampleCount, "Area-measure fixture lost an outgoing surface sample.");
        mean += q.value / 128.0;
    }
    require(std::abs(mean - 0.6) < 0.035, "Visibility samples do not follow surface-area measure.");
}

void testVisibleMaterials() {
    std::vector<Polygon> polygons{quad(.1f,.1f,.9f,.9f,.7f), quad(.1f,.1f,.9f,.9f,.3f)};
    std::vector<VisibleABSDFInput> inputs{
        {float3(1,0,0),float4(0,.4f,0,1),float3(0,0,1),polygons[0].calcArea(),0},
        {float3(0,0,1),float4(0,.8f,0,1),float3(0,0,1),polygons[1].calcArea(),0}};
    PolygonRange range; range.count=2;
    VisibilityMaskBake::ProjectionMaps scratch;
    VisibilityMask::Data mask;
    auto material=bakeVisibleMaterial(inputs,polygons,range,0,scratch,&mask);
    require(std::abs(material.area-inputs[0].area-inputs[1].area)<1e-6f,"Geometry area counted multiple times.");
    const auto& front=material.lobes[VisibleNormalIndex8(float3(0,0,1))];
    const auto& back=material.lobes[VisibleNormalIndex8(float3(0,0,-1))];
    require(front.diffuse[0]>.99f && front.diffuse[2]<1e-6f,"Hidden blue material leaked into the red front.");
    require(back.diffuse[2]>.99f && back.diffuse[0]<1e-6f,"Reverse view did not select the blue back.");
    require(mask.sourceLobes()==material.sourceLobes(),"Mask compaction differs from visible material.");
    auto withoutMask=bakeVisibleMaterial(inputs,polygons,range,0,scratch);
    require(std::memcmp(&material,&withoutMask,sizeof(material))==0,"Mask changed material fitting.");
}

void testVisibleNormalAreaFit() {
    // Thin parallel sheets have the same raster footprint in both principal
    // views, but different shading normals on the two visible outer sheets.
    // The hidden middle sheet biases the principal normal toward the rear.
    std::vector<Polygon> polygons{quad(.1f,.1f,.9f,.9f,.5002f),
                                  quad(.1f,.1f,.9f,.9f,.5f),
                                  quad(.1f,.1f,.9f,.9f,.4998f)};
    const float3 frontNormal(0, 0, 1), rearNormal(.6f, 0, .8f);
    std::vector<VisibleABSDFInput> inputs{
        {float3(1,0,0),float4(0,.4f,0,1),frontNormal,polygons[0].calcArea(),0},
        {float3(0,1,0),float4(0,.4f,0,1),rearNormal,polygons[1].calcArea(),0},
        {float3(0,0,1),float4(0,.4f,0,1),rearNormal,polygons[2].calcArea(),0}};
    PolygonRange range; range.count = uint32_t(polygons.size());
    VisibilityMaskBake::ProjectionMaps scratch;
    const auto material = bakeVisibleMaterial(inputs, polygons, range, 0, scratch);
    const uint32_t frontIndex = VisibleNormalIndex8(frontNormal);
    const uint32_t backIndex = VisibleNormalIndex8(-rearNormal);
    const auto& front = material.lobes[frontIndex];
    const auto& back = material.lobes[backIndex];
    const float3 visibleFront(front.normal[0], front.normal[1], front.normal[2]);
    const float3 visibleBack(back.normal[0], back.normal[1], back.normal[2]);
    require(length(visibleFront - frontNormal) < 1e-5f && length(visibleBack + rearNormal) < 1e-5f,
            "Hidden sheets changed the visible outer normals.");
    const float3 principal = safeNormalize(frontNormal + 2.0f * rearNormal);
    require(length(scratch.directions[frontIndex] - principal) < 1e-5f &&
            length(scratch.directions[backIndex] + principal) < 1e-5f,
            "Visible-area sampling no longer uses the original principal directions.");
    // Reconstruct areas exactly as the renderer does. Equal measured areas
    // must stay equal even though the stored visible normals are asymmetric.
    const float frontArea = front.weight * dot(visibleFront, principal);
    const float backArea = back.weight * dot(visibleBack, -principal);
    require(frontArea > 0 && std::abs(frontArea - backArea) < 1e-5f,
            "Area fit does not use the visible normals used by the renderer.");
    require(std::abs(front.weight + back.weight - 2.0f) < 1e-5f,
            "Visible-area amplitudes lost their common normalization.");
}

void testMaterialFiles(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    VisibleMaterialFile::Data data; data.baked=1; data.area=1;
    data.lobes[7].weight=2; data.lobes[7].normal[2]=-1;
    VisibilityMask::Data mask; mask.metadata=(1u<<7)|(1u<<8); mask.masks[0]=UINT32_MAX;
    VisibleMaterialFile::Fingerprint voxel; voxel.append("legacy",6);
    const auto mp=(dir/"paired.vbm").string(), vp=(dir/"paired.vmat").string();
    VisibilityMaskFile::write(mp,{mask},voxel);
    const auto maskId=VisibleMaterialFile::fingerprint(mp);
    VisibleMaterialFile::write(vp,{data},3,1,voxel,&maskId);
    VisibleMaterialFile::Reader reader(vp,1,3,voxel);
    reader.validateMasks(mp);
    require(reader.read(0,1)[0].sourceLobes()==128,"Material file round trip failed.");
    requireThrows([&]{ reader.read(1,1); },"Out-of-range material read accepted.");
    auto other=voxel;other.hash++;
    requireThrows([&]{ VisibleMaterialFile::Reader r(vp,1,3,other); },"Stale main file accepted.");
    mask.masks[0]=1; VisibilityMaskFile::write(mp,{mask},voxel);
    requireThrows([&]{ reader.validateMasks(mp); },"A different mask bake was accepted.");
    requireThrows([&]{ VisibleMaterialFile::Reader r(vp,2,3,voxel); },"Mismatched node count accepted.");
    auto invalid=data; invalid.lobes[0].weight=std::numeric_limits<float>::quiet_NaN();
    requireThrows([&]{ VisibleMaterialFile::validate(invalid); },"Non-finite material accepted.");
}

void testPackedMaterials(const std::filesystem::path& dir) {
    namespace VM = VisibleMaterialFile;
    const auto path = (dir/"packed-material.vmat").string();
    VM::Fingerprint voxel;
    VM::Data empty;
    empty.baked = 1;
    empty.area = 0.125f;
    VM::Data sparse = empty;
    for (uint32_t slot : {1u, 7u}) {
        auto& l = sparse.lobes[slot];
        l.normal[0] = 1;
        l.weight = float(slot);
        l.rough = 0.25f;
        l.diffuse[2] = float(slot) / 8;
    }
    VM::Data full = empty;
    for (auto& l : full.lobes) l = sparse.lobes[1];
    const std::vector<VM::Data> input{sparse, empty, sparse, full};
    VM::write(path, input, 6, 2, voxel);
    {
        const auto unchanged = (dir / "unchanged-enabled.vmat").string();
        VM::write(unchanged, input, 6, 2, voxel, nullptr, true);
        std::ifstream off(path, std::ios::binary), on(unchanged, std::ios::binary);
        using Byte = std::istreambuf_iterator<char>;
        require(off && on && std::equal(Byte(off), Byte(), Byte(on), Byte()),
                "An unaffected scene changed bytes when mirror spread was enabled.");
    }
    const uint64_t poolStart = sizeof(VM::Header) + input.size() * sizeof(VM::PackedRecord);
    require(std::filesystem::file_size(path) == poolStart + 12 * sizeof(VM::Lobe), "VMT2 retained unused lobe slots.");
    {
        VM::Reader reader(path, 4, 6, voxel);
        require(reader.header.version == 2 && reader.packedLobeCount() == 12, "Wrong VMT2 pool size.");
        const auto chunk = reader.readPacked(1, 3);
        require(chunk.records.size() == 3 && chunk.lobes.size() == 10 &&
                chunk.records[0].sourceMask == 0 && chunk.records[0].firstLobe == 0 &&
                chunk.records[1].sourceMask == 0x82 && chunk.records[1].firstLobe == 0 &&
                chunk.records[2].sourceMask == 0xff && chunk.records[2].firstLobe == 2,
                "Incorrect relative VMT2 chunk offsets.");
        require(chunk.lobes[0].weight == 1 && chunk.lobes[1].weight == 7, "Sparse source slots changed order.");
        require(reader.readPacked(4, 0).records.empty(), "Empty VMT2 range failed.");
        const auto expanded = reader.read(0, 4);
        require(std::memcmp(input.data(), expanded.data(), input.size() * sizeof(VM::Data)) == 0,
                "VMT2 round trip changed active floats, source slots or baked flag.");
    }
    // Change bytes independently so a bad offset cannot borrow another voxel's lobe.
    const auto patched = (dir/"bad-packed-material.vmat").string();
    auto patch = [&](uint64_t offset, uint32_t value) {
        std::filesystem::copy_file(path, patched, std::filesystem::copy_options::overwrite_existing);
        std::fstream file(patched, std::ios::in | std::ios::out | std::ios::binary);
        file.seekp(offset);
        file.write(reinterpret_cast<const char*>(&value), sizeof(value));
        require(bool(file), "Could not write corrupt VMT2 fixture.");
    };
    patch(sizeof(VM::Header) + sizeof(VM::PackedRecord), 1);
    requireThrows([&]{ VM::Reader r(patched, 4, 6, voxel); }, "Overlapping VMT2 directory spans accepted.");
    patch(sizeof(VM::Header) + offsetof(VM::PackedRecord, sourceMask), 0x102);
    requireThrows([&]{ VM::Reader r(patched, 4, 6, voxel); }, "Invalid VMT2 source mask accepted.");
    patch(poolStart, 0);
    requireThrows([&]{ VM::Reader r(patched, 4, 6, voxel); r.readPacked(0, 1); }, "Zero-weight VMT2 pool lobe accepted.");
    patch(poolStart + offsetof(VM::Lobe, rough), std::bit_cast<uint32_t>(-.25f));
    requireThrows([&]{ VM::Reader r(patched, 4, 6, voxel); r.readPacked(0, 1); }, "Negative lobe roughness accepted without feature bit.");
    auto mirror = sparse;
    mirror.lobes[1].rough = -.25f;
    const auto mirrorPath = (dir / "mirror.vmat").string();
    VM::write(mirrorPath, {mirror}, 6, 0, voxel, nullptr, true);
    {
        VM::Reader reader(mirrorPath, 1, 6, voxel);
        const auto lobe = reader.read(0, 1)[0].lobes[1];
        require(reader.header.reserved[0] == VM::MirrorNormalSpread && lobe.specularRoughness() == .25f &&
                lobe.materialRoughness() == 0, "Mirror width did not round trip.");
    }
    std::filesystem::resize_file(patched, std::filesystem::file_size(patched) - sizeof(VM::Lobe));
    requireThrows([&]{ VM::Reader r(patched, 4, 6, voxel); }, "Missing VMT2 pool lobe accepted.");
    VM::write(path, {}, 6, 0, voxel);
    {
        VM::Reader reader(path, 0, 6, voxel);
        require(reader.packedLobeCount() == 0 && reader.read(0, 0).empty(), "Empty VMT2 bake failed.");
    }

    // VMT1 can mark unbaked dense LODs. The renderer requests only baked ranges.
    VM::Header h;
    h.magic = 0x31544d56u;
    h.version = 1;
    h.recordBytes = sizeof(VM::Data);
    h.nodeCount = 3;
    h.maxDepth = 6;
    h.voxelBytes = voxel.bytes;
    h.voxelHash = voxel.hash;
    const VM::Data legacy[] = {VM::Data{}, sparse, empty};
    {
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(&h), sizeof(h));
        file.write(reinterpret_cast<const char*>(legacy), sizeof(legacy));
        require(bool(file), "Could not write VMT1 fixture.");
    }
    VM::Reader legacyReader(path, 3, 6, voxel);
    require(!legacyReader.read(0, 1)[0].baked && legacyReader.packedLobeCount() == 2, "Legacy baked flag lost.");
    const auto legacyChunk = legacyReader.readPacked(1, 2);
    require(legacyChunk.records[0].sourceMask == 0x82 && legacyChunk.records[1].firstLobe == 2 &&
            legacyChunk.lobes.size() == 2 && legacyChunk.lobes[1].weight == 7,
            "Legacy VMT1 active material differs from VMT2.");
    requireThrows([&]{ legacyReader.readPacked(0, 1); }, "Unbaked legacy voxel accepted for rendering.");
}

void testFiles(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    const auto path = (dir / "roundtrip.vbm").string();
    std::vector<VisibilityMask::Data> records(2);
    records[0].metadata = 0x0104;
    records[0].masks.fill(0xffffffffu);
    VisibilityMaskFile::Fingerprint fingerprint;
    const std::string source = "paired voxel bytes";
    fingerprint.append(source.data(), source.size());
    VisibilityMaskFile::write(path, records, fingerprint);
    const auto loaded = VisibilityMaskFile::read(path, 2, fingerprint);
    require(loaded[0].masks == records[0].masks && loaded[0].metadata == records[0].metadata,
            "Mask serialization round trip failed.");
    auto stale = fingerprint;
    ++stale.hash;
    requireThrows([&] { VisibilityMaskFile::read(path, 2, stale); }, "Stale companion accepted.");
    requireThrows([&] { VisibilityMaskFile::read(path, 3, fingerprint); }, "Wrong node count accepted.");
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
    requireThrows([&] { VisibilityMaskFile::read(path, 2, fingerprint); }, "Truncated companion accepted.");
    records[0].metadata = 0x0004; // Invalidate lobe but leave its bits set.
    VisibilityMaskFile::write(path, records, fingerprint);
    requireThrows([&] { VisibilityMaskFile::read(path, 2, fingerprint); }, "Invalid payload metadata accepted.");
    std::filesystem::remove(path);
}
} // namespace

int main(int argc, char** argv) {
    try {
        testQueries();
        testFilteredQueries();
        testVisibleMaterials();
        testVisibleNormalAreaFit();
        testMaterialFiles(argc > 1 ? argv[1] : "visibility-mask-test-output");
        testPackedMaterials(argc > 1 ? argv[1] : "visibility-mask-test-output");
        testLayers();
#if defined(LSV_MASK_BVH)
        testThinLayersAndEdges();
#else
        testRayTraversal();
        testSubpixelBlocker();
#endif
        testOppositeShadows();
        testSubpixelSource();
        testCloseOccluder();
        testAreaMeasure();
        testFiles(argc > 1 ? argv[1] : "visibility-mask-test-output");
        std::cout << "Visibility mask tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Visibility mask test failed: " << error.what() << '\n';
        return 1;
    }
}
