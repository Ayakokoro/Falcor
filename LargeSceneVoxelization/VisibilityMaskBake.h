#pragma once
#include "BakeTiming.h"
#include "VisibilityMask.h"
#include "VisibleABSDF.h"
#include "Polygon.h"
#if defined(LSV_MASK_BVH)
#include "MaskBVHExperiment.h"
#else
#include "MaskRay.h"
#endif
#include <limits>
#include <stdexcept>
#include <tuple>

namespace VisibilityMaskBake {

// Only the original CPU ablation needs depth maps for the mask directions.
struct ProjectionMaps {
    static constexpr uint32_t PixelCount = PROJ_RES * PROJ_RES;
#if defined(LSV_MASK_BVH)
    static constexpr uint32_t ViewCount = VisibilityMask::ProjectionCount;
#else
    static constexpr uint32_t ViewCount = VISIBLE_LOBE_COUNT;
    std::vector<MaskRay::Node> tree;
#endif
    std::vector<float> depths;
    std::vector<uint32_t> ids;
    std::vector<float3> directions;
    std::vector<Basis2> bases;

    explicit ProjectionMaps(uint32_t count = ViewCount)
        : depths(size_t(count) * PixelCount), ids(size_t(count) * PixelCount),
          directions(count), bases(count) {}

    float* depthData(uint32_t k) { return depths.data() + size_t(k) * PixelCount; }
    uint32_t* idData(uint32_t k) { return ids.data() + size_t(k) * PixelCount; }
    const float* depthData(uint32_t k) const { return depths.data() + size_t(k) * PixelCount; }
    const uint32_t* idData(uint32_t k) const { return ids.data() + size_t(k) * PixelCount; }

#if defined(LSV_MASK_BVH)
    void rasterize(uint32_t k, const PolygonRange& range,
                   const std::vector<Polygon>& polygons, const float3& dir) {
        directions[k] = dir;
        bases[k] = orthonormal_basis(dir);
        std::fill_n(depthData(k), PixelCount, std::numeric_limits<float>::max());
        std::fill_n(idData(k), PixelCount, UINT32_MAX);
        range.rasterizeDepth(polygons, dir, depthData(k), idData(k));
    }
#endif
};

#if defined(LSV_MASK_BVH)
// The only occluder available is the polygon owning this depth texel. Correct
// its depth to the query location using its plane; do not use a large slope
// bias that would merge nearby layers. Empty texels / uncovered texel corners
// mean no *observed* occluder, a deliberately bright raster approximation.
inline bool visible(const ProjectionMaps& maps, uint32_t d,
                    const std::vector<Polygon>& polygons, const float3& center,
                    const float3& point, uint32_t sourcePolygon) {
    const Basis2& basis = maps.bases[d];
    const float3 relative = point - center;
    const float2 p(dot(relative, basis.u), dot(relative, basis.w));
    const int x = int(std::floor((p.x + PROJ_HALF_SIZE) / PROJ_PIXEL_SIZE));
    const int y = int(std::floor((p.y + PROJ_HALF_SIZE) / PROJ_PIXEL_SIZE));
    if (x < 0 || y < 0 || x >= PROJ_RES || y >= PROJ_RES) return false;
    const uint32_t pixel = uint32_t(y * PROJ_RES + x);
    const uint32_t owner = maps.idData(d)[pixel];
    if (owner == UINT32_MAX || owner == sourcePolygon) return true;
    const Polygon& occluder = polygons[owner];
    const float nd = dot(occluder.normal, maps.directions[d]);
    if (std::abs(nd) < 1e-6f) return true;
    const float2 texel(-PROJ_HALF_SIZE + (float(x) + 0.5f) * PROJ_PIXEL_SIZE,
                       -PROJ_HALF_SIZE + (float(y) + 0.5f) * PROJ_PIXEL_SIZE);
    const float3 offset = (p.x - texel.x) * basis.u + (p.y - texel.y) * basis.w;
    const float ownerDepth = maps.depthData(d)[pixel] + dot(occluder.normal, offset) / nd;
    constexpr float DepthEpsilon = 1e-5f; // Units of the normalized node edge.
    if (-dot(relative, maps.directions[d]) <= ownerDepth + DepthEpsilon) return true;

    float2 projected[MAX_VERTEX_COUNT];
    for (uint32_t v = 0; v < occluder.count; ++v) {
        const float3 q = occluder.vertices[v] - center;
        projected[v] = float2(dot(q, basis.u), dot(q, basis.w));
    }
    for (uint32_t v = 1; v + 1 < occluder.count; ++v)
        if (pointInTriangle(p, projected[0], projected[v], projected[v + 1])) return false;
    return true;
}
#else
struct MaskDirections {
    std::array<float3, VisibilityMask::ProjectionCount> directions;
    std::vector<MaskRay::Ray> rays;
    MaskDirections() {
        rays.reserve(directions.size());
        for (uint32_t d = 0; d < directions.size(); ++d) {
            directions[d] = d < VisibilityMask::DirectionCount ? VisibilityMask::direction(d)
                : VisibilityMask::direction(d - VisibilityMask::SelectionOffset, 4);
            rays.emplace_back(directions[d]);
        }
    }
};
#endif

struct Stats {
    uint64_t candidates = 0;
    uint64_t acceptedSamples = 0;
    uint64_t activeLobes = 0;
    uint64_t invalidLobes = 0;
    uint64_t frontDirections = 0;
    uint64_t unsupportedFrontDirections = 0;

    Stats& operator+=(const Stats& other) {
        candidates += other.candidates;
        acceptedSamples += other.acceptedSamples;
        activeLobes += other.activeLobes;
        invalidLobes += other.invalidLobes;
        frontDirections += other.frontDirections;
        unsupportedFrontDirections += other.unsupportedFrontDirections;
        return *this;
    }
};

// Per-node deterministic PRNG; no shared state or dependence on worker order.
inline uint32_t nodeSeed(const int3& cell, uint32_t level) {
    return uint32_t(cell.x) * 0x8da6b343u ^ uint32_t(cell.y) * 0xd8163841u ^
           uint32_t(cell.z) * 0xcb1ab31fu ^ level * 0x9e3779b9u;
}

inline bool sourceOrder(const TriangleRef& x, const TriangleRef& y) {
    return std::tie(x.instanceIdx, x.meshID, x.triangleID, x.materialID) <
           std::tie(y.instanceIdx, y.meshID, y.triangleID, y.materialID);
}

struct Random {
    uint32_t state;
    explicit Random(uint32_t seed) : state(seed) {}
    double next() {
        state += 0x9e3779b9u;
        uint32_t x = state;
        x = (x ^ (x >> 16)) * 0x21f0aaadu;
        x = (x ^ (x >> 15)) * 0x735a2d97u;
        x ^= x >> 15;
        return (double(x) + 0.5) * (1.0 / 4294967296.0);
    }
};

inline double triangleArea(const Polygon& p, uint32_t fan) {
    return 0.5 * double(length(cross(p.vertices[fan] - p.vertices[0],
                                     p.vertices[fan + 1] - p.vertices[0])));
}

// Bounded rejection sampling. All accepted points in a lobe have equal area
// weight; a lobe that cannot fill its allocation is invalidated, not padded.
constexpr uint32_t AttemptsPerSample = 256;
struct AreaEntry { uint32_t polygon; double cumulativeArea; };

#if defined(LSV_MASK_PROJECTION)
} // namespace VisibilityMaskBake
#include "ProjectionMaskExperiment.h"
namespace VisibilityMaskBake {
#endif

inline VisibilityMask::Data bake(const VisibleABSDF& absdf, const PolygonRange& range,
                                 const std::vector<Polygon>& polygons,
                                 const std::vector<uint32_t>& lobePairs,
#if defined(LSV_MASK_PROJECTION)
                                 const std::vector<VisibleABSDFInput>& surfaces,
#endif
                                 ProjectionMaps& maps, uint32_t seed, Stats& stats,
                                 BakeTiming::Worker* timings = nullptr) {
    BakeTiming::Scope timer(timings, BakeTiming::Task::MaskSetup);
    if (range.localHead != 0 || range.count != polygons.size() || lobePairs.size() != polygons.size())
        throw std::invalid_argument("Visibility masks require a complete node polygon block.");
    VisibilityMask::Data result;
    std::array<uint32_t, VISIBLE_LOBE_COUNT> sourceLobes{};
    uint32_t lobeCount = 0;
    for (uint32_t k = 0; k < VISIBLE_LOBE_COUNT; ++k) {
        if (!absdf.lobes[k].isValid()) continue;
        result.metadata |= 1u << k;
        sourceLobes[lobeCount++] = k;
    }
    stats.activeLobes += lobeCount;
#if defined(LSV_MASK_DENSITY)
    MaskDensityStudy::row.reset(uint32_t(polygons.size()));
#endif
#if defined(LSV_MASK_BVH)
    auto& probe = MaskBVHExperiment::pending;
    probe = {};
    probe.done = true;
    probe.full.metadata = result.metadata;
#endif
    if (lobeCount == 0) return result;

    constexpr uint32_t firstView = VisibilityMask::SelectionOffset;
    const float3 center = float3(range.cellInt) + float3(0.5f);
#if !defined(LSV_MASK_BVH)
    timer.next(timings, BakeTiming::Task::MaskAcceleration);
    static const MaskDirections views;
    const auto& directions = views.directions;
    MaskRay::build(polygons, center, maps.tree);
    const auto isVisible = [&](uint32_t d, float3 point, uint32_t source) {
        return views.rays[d].visible(maps.tree, polygons, center, point, source);
    };
#else
    if (maps.directions.size() < VisibilityMask::ProjectionCount)
        throw std::invalid_argument("The raster ablation requires all direction maps.");
    const auto isVisible = [&](uint32_t d, float3 point, uint32_t source) {
        return visible(maps, d, polygons, center, point, source);
    };
#if defined(LSV_MASK_PROJECTION)
    timer.next(timings, BakeTiming::Task::MaskSampling);
    std::vector<float3> directions(VisibilityMask::DirectionCount);
    for (uint32_t d = 0; d < directions.size(); ++d) directions[d] = VisibilityMask::direction(d);
    MaskBVHExperiment::Cell bvh(polygons, center, directions);
    probe.paired = ProjectionMaskExperiment::project(absdf, surfaces, lobePairs, maps, directions,
                                                     center, bvh, seed, result.sourceLobes(), probe.sampling);
    maps.directions = directions;
#else
    timer.next(timings, BakeTiming::Task::MaskAcceleration);
    const auto& directions = maps.directions;
    std::vector<uint8_t> eligible(polygons.size(), 0);
    for (uint32_t d = 0; d < VisibilityMask::ProjectionCount; ++d) {
        const auto dir = d < VisibilityMask::DirectionCount ? VisibilityMask::direction(d)
                                                          : VisibilityMask::direction(d - firstView, 4);
        maps.rasterize(d, range, polygons, dir);
        if (d < firstView) continue;
        const uint32_t* owners = maps.idData(d);
        for (uint32_t p = 0; p < ProjectionMaps::PixelCount; ++p)
            if (owners[p] != UINT32_MAX) eligible[owners[p]] = 1;
    }
#endif
#endif

    timer.next(timings, BakeTiming::Task::MaskSampling);
    // Shard merge order depends on clip-worker partitioning. Give the area
    // CDF a stable source-triangle order before drawing deterministic samples.
    std::vector<uint32_t> candidates;
    for (uint32_t p = 0; p < polygons.size(); ++p) {
#if defined(LSV_MASK_BVH) && !defined(LSV_MASK_PROJECTION)
        if (!eligible[p]) continue;
#endif
        candidates.push_back(p);
    }
    std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
        return sourceOrder(polygons[a].triRef, polygons[b].triRef);
    });

#if defined(LSV_MASK_BVH)
#if !defined(LSV_MASK_PROJECTION)
    MaskBVHExperiment::Cell bvh(polygons, center, maps.directions);
#endif
    // Replay the same RNG, CDF construction and acceptance code twice. Only
    // the second pass changes the candidate set and uses BVH for acceptance.
    const auto run = [&](bool full, VisibilityMask::Data& result, Stats& stats) {
#endif
    std::vector<AreaEntry> distribution;
    for (uint32_t k = 0; k < lobeCount; ++k) {
        const uint32_t original = sourceLobes[k];
        const uint32_t begin = VisibilityMask::SampleCount * k / lobeCount;
        const uint32_t desired = VisibilityMask::SampleCount * (k + 1) / lobeCount - begin;
        uint64_t front = 0;
        for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d)
            if (dot(absdf.lobes[original].normal, directions[d]) > 1e-5f)
                front |= uint64_t(1) << d;
        stats.frontDirections += std::popcount(front);
        uint64_t selectionFront = front;
        if constexpr (firstView != 0) {
            selectionFront = 0;
            for (uint32_t d = 0; d < VisibilityMask::SelectionCount; ++d)
                if (dot(absdf.lobes[original].normal, directions[firstView+d]) > 1e-5f)
                    selectionFront |= uint64_t(1) << d;
        }

        distribution.clear();
        double totalArea = 0;
        for (uint32_t p : candidates) {
            if ((lobePairs[p] & 15u) != original && ((lobePairs[p] >> 4) & 15u) != original)
                continue;
            double area = 0;
            for (uint32_t v = 1; v + 1 < polygons[p].count; ++v) area += triangleArea(polygons[p], v);
            if (!(area > 0) || !std::isfinite(area)) continue;
            totalArea += area;
            distribution.push_back({p, totalArea});
        }

        Random random(seed ^ (0x85ebca6bu * (original + 1)));
        uint32_t accepted = 0;
#if defined(LSV_MASK_DENSITY)
        const uint32_t first = MaskDensityStudy::capacity * k / lobeCount;
        const uint32_t budget = MaskDensityStudy::capacity * (k+1) / lobeCount - first;
        auto& row = MaskDensityStudy::row;
        auto& retained = row.counts[k];
        for (uint32_t attempt = 0; totalArea > 0 && selectionFront && retained < budget &&
             attempt < budget * AttemptsPerSample; ++attempt) {
#else
        for (uint32_t attempt = 0; totalArea > 0 && selectionFront && accepted < desired &&
             attempt < desired * AttemptsPerSample; ++attempt) {
#endif
            ++stats.candidates;
            const double target = random.next() * totalArea;
            auto entry = std::lower_bound(distribution.begin(), distribution.end(), target,
                [](const AreaEntry& e, double value) { return e.cumulativeArea < value; });
            const Polygon& polygon = polygons[entry->polygon];
            double localArea = target - (entry == distribution.begin() ? 0.0 : (entry - 1)->cumulativeArea);
            uint32_t fan = 1;
            while (fan + 2 < polygon.count) {
                const double area = triangleArea(polygon, fan);
                if (localArea < area) break;
                localArea -= area;
                ++fan;
            }
            const float root = float(std::sqrt(random.next()));
            const float v = float(random.next());
#if defined(LSV_MASK_BVH)
            // Retain the archived raster/BVH comparison's absolute-coordinate rounding.
            const float3 point = (1.0f - root) * polygon.vertices[0] +
                root * (1.0f - v) * polygon.vertices[fan] + root * v * polygon.vertices[fan + 1];
#else
            // Interpolate locally so large grid coordinates do not shift the ray origin.
            const float3 point = (1.0f - root) * (polygon.vertices[0] - center) +
                root * (1.0f - v) * (polygon.vertices[fan] - center) + root * v * (polygon.vertices[fan + 1] - center);
#endif
            uint64_t signature = 0;
#if defined(LSV_MASK_BVH)
            if (full) signature = bvh.signature(point, entry->polygon);
            else
#endif
            for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d)
                if (isVisible(d, point, entry->polygon)) signature |= uint64_t(1) << d;
            if constexpr (firstView != 0) {
                bool accept = false;
                for (uint32_t d = 0; d < VisibilityMask::SelectionCount && !accept; ++d)
                    accept = (selectionFront & (uint64_t(1) << d)) && isVisible(firstView+d, point, entry->polygon);
                if (!accept) continue;
            } else if (!(signature & front)) continue;
#if defined(LSV_MASK_DENSITY)
            const uint32_t dst = first + retained++;
            const auto np = surfaces[entry->polygon].normal;
            const auto side = (lobePairs[entry->polygon] & 15u) == original ? np : -np;
            const auto ng = normalize(cross(polygon.vertices[fan] - polygon.vertices[0],
                                            polygon.vertices[fan+1] - polygon.vertices[0]));
            row.signatures[dst] = uint16_t(signature);
            row.normals[dst] = dot(ng, side) < 0.f ? -ng : ng;
            // Preserve the normal 32-slot writer, including its rejection cap.
            if (retained > desired || attempt >= desired * AttemptsPerSample) continue;
#endif
            const uint32_t index = begin + accepted++;
            const uint32_t sampleBit = 1u << (index % 32);
#if defined(LSV_MASK_BVH)
            if (!full) {
                // This is after selection. Even a fully occluded point keeps
                // its original slot and validity. No further draws or retries.
                const auto actual = bvh.signature(point, entry->polygon);
                for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d)
                    if (actual & (1u << d)) probe.paired.masks[d] |= sampleBit;
            }
#endif
            for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d)
                if (signature & (uint64_t(1) << d)) result.masks[(index / 32) * VisibilityMask::DirectionCount + d] |= sampleBit;
        }
        if (accepted == desired) {
            result.metadata |= 1u << (8 + k);
            stats.acceptedSamples += accepted;
        } else {
            ++stats.invalidLobes;
        }
        for (uint32_t d = 0; d < VisibilityMask::DirectionCount; ++d) {
            bool supported = false;
            for (uint32_t w = 0; w < VisibilityMask::WordCount; ++w) {
                uint32_t& mask = result.masks[w * VisibilityMask::DirectionCount + d];
                const uint32_t bits = VisibilityMask::lobeBits(k, lobeCount, w);
                if (accepted != desired) mask &= ~bits;
#if defined(LSV_MASK_BVH)
                if (!full && accepted != desired) probe.paired.masks[d] &= ~bits;
#endif
                supported |= (mask & bits) != 0;
            }
            if ((front & (uint64_t(1) << d)) && !supported) ++stats.unsupportedFrontDirections;
        }
    }
#if defined(LSV_MASK_BVH)
    };
#if defined(LSV_MASK_PROJECTION)
    run(true, result, stats);
    probe.full = ProjectionMaskExperiment::mix(result, probe.paired, seed, probe.sampling);
#else
    run(false, result, stats);
    probe.paired.metadata = result.metadata;
    candidates.resize(polygons.size());
    for (uint32_t i = 0; i < candidates.size(); ++i) candidates[i] = i;
    std::stable_sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
        return sourceOrder(polygons[a].triRef, polygons[b].triRef);
    });
    Stats fullStats;
    run(true, probe.full, fullStats);
#endif
#endif
    return result;
}

} // namespace VisibilityMaskBake
