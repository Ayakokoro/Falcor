#pragma once

// Opt-in diagnostic baker for the small Moana voxel experiment. Built only
// by scripts/joint_bvh.py. Files use compact lobe order, never thread order.
#include "VisibilityMaskBake.h"
#include "VoxelizationCore.h"
#include <embree3/rtcore.h>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#if defined(LSV_ARCADE_JOINT)
#include <mutex>
#endif

namespace JointVisibilityBake {
#if defined(LSV_ARCADE_SWEEP)
constexpr unsigned samples = 4096;
#else
constexpr unsigned samples = 128;
#endif
constexpr unsigned views = 64;
constexpr float angleDegrees[4] = {2, 5, 10, 20};
using Directions = std::array<std::array<float3, views>, 5>;

// Use the exact material groups from the CPU baker, but retain the geometric
// normal for the projected-area weight on each sampled side of a surface.
struct Point {
    float3 n;
    std::array<uint32_t, 10> masks{};
};
static_assert(sizeof(Point) == 52 && sizeof(float3) == 12);

#if defined(LSV_ARCADE_JOINT)
// Compact stream for large, mostly planar architectural grids. A single
// source polygon has no possible occluder under the same-polygon filter.
struct ArcadeStream {
    std::mutex lock;
    std::ofstream index, records;
    explicit ArcadeStream(const std::filesystem::path& dir) {
        for (auto file : {&index, &records})
            file->exceptions(std::ios_base::badbit | std::ios_base::failbit);
        index.open(dir / "nodes.bin", std::ios::binary);
        records.open(dir / "samples.bin", std::ios::binary);
    }
    void node(uint32_t payload, uint32_t bits, uint32_t count) {
        uint32_t row[] = {payload, bits, count};
        std::lock_guard guard(lock);
        index.write(reinterpret_cast<const char*>(row), sizeof(row));
    }
    void record(uint32_t payload, uint32_t k, const std::array<Point, samples>& points,
                const std::array<uint8_t, samples>& eval) {
        // Encode the identity visibility function by omission. A test blocked
        // in even a single direction retains the full, unmodified sample set.
        bool identity = true;
        for (unsigned s = 0; s < samples && identity; ++s) {
            identity = eval[s] == 15;
            for (auto w : points[s].masks) identity &= w == UINT32_MAX;
        }
        if (identity) return;
        uint32_t row[] = {payload, k};
        std::lock_guard guard(lock);
        records.write(reinterpret_cast<const char*>(row), sizeof(row));
        records.write(reinterpret_cast<const char*>(points.data()), sizeof(points));
        records.write(reinterpret_cast<const char*>(eval.data()), sizeof(eval));
    }
};
#endif

inline void check(RTCDevice device) {
    if (rtcGetDeviceError(device) != RTC_ERROR_NONE) throw std::runtime_error("Joint reference Embree error");
}

struct Experiment {
    RTCDevice device = nullptr;
    std::filesystem::path directory;
    std::array<float3, 4> eval;
    Directions directions;

    Experiment() {
        const char* destination = std::getenv("LSV_JOINT_DIRECTORY");
        if (!destination || !*destination) throw std::runtime_error("Set LSV_JOINT_DIRECTORY");
        directory = destination;
        std::ifstream f(directory / "lights.f32", std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(eval.data()), sizeof(eval))) throw std::runtime_error("Missing lights.f32");
        for (const auto& v : eval)
            if (!(std::abs(dot(v,v) - 1.f) < 1.e-5f)) throw std::runtime_error("Non-unit evaluation vector");
        // Each view gets a distinct azimuth for its small-angle set.
        for (unsigned d = 0; d < views; ++d) {
            const float3 v = VisibilityMask::direction(d, 8);
            directions[0][d] = v;
            const Basis2 b = orthonormal_basis(v);
            const float phi = 2.39996323f * d;
            const float3 t = std::cos(phi) * b.u + std::sin(phi) * b.w;
            for (unsigned k = 0; k < 4; ++k) {
                const float theta = angleDegrees[k] * (M_PI_F / 180.f);
                directions[k + 1][d] = safeNormalize(std::cos(theta)*v + std::sin(theta)*t);
            }
        }
        std::ofstream out(directory / "directions.f32", std::ios::binary);
        out.exceptions(std::ios_base::failbit | std::ios_base::badbit);
        out.write(reinterpret_cast<const char*>(&directions), sizeof(directions));
        out.close();
        device = rtcNewDevice("threads=1");
        if (!device) throw std::runtime_error("Cannot create an Embree device");
        check(device);
    }
    ~Experiment() { if (device) rtcReleaseDevice(device); }
};

// One clipped polygon can produce several fan triangles. Discard only hits
// on that same polygon, including hits close to internal triangulation edges.
inline void rejectSelf(const RTCFilterFunctionNArguments* args) {
    const auto owners = static_cast<const uint32_t*>(args->geometryUserPtr);
    for (uint32_t i = 0; i < args->N; ++i) {
        if (args->valid[i] && owners[RTCHitN_primID(args->hit, args->N, i)] == RTCRayN_id(args->ray, args->N, i))
            args->valid[i] = 0;
    }
}

struct Entry {
    double total;
    uint32_t polygon;
    uint32_t fan;
};
struct Distribution {
    std::vector<Entry> entries;
    double area = 0;
    void push(uint32_t polygon, uint32_t fan, double a) {
        area += a;
        entries.push_back({area, polygon, fan});
    }
};

inline void sample(const VoxelizationCore::AnalysisResult& result, const VoxelizationCore::NodeData& node,
                   unsigned payload) {
    static const Experiment context;
    const auto& inputs = result.jointInputs;
    const auto& polygons = node.polygons;
    if (inputs.size() != polygons.size()) throw std::runtime_error("Joint reference requires CPU material fitting");
    const auto bits = result.visibleMaterial.sourceLobes();
#if defined(LSV_ARCADE_SWEEP)
    static const auto targets = [&] {
        std::ifstream in(context.directory / "targets.txt");
        std::vector<unsigned> result;
        unsigned id;
        while (in >> id) result.push_back(id);
        if (result.empty()) throw std::runtime_error("Missing sweep payload IDs");
        return result;
    }();
    if (std::find(targets.begin(), targets.end(), payload) == targets.end()) return;
#endif
#if defined(LSV_ARCADE_JOINT)
    static ArcadeStream archive(context.directory);
    archive.node(payload, bits, uint32_t(polygons.size()));
    if (polygons.size() == 1) return;
#endif
    if (!bits) return;
    const auto device = context.device;
    using Scene = std::unique_ptr<RTCSceneTy, decltype(&rtcReleaseScene)>;
    using Geometry = std::unique_ptr<RTCGeometryTy, decltype(&rtcReleaseGeometry)>;
    std::vector<uint32_t> owners;
    Scene scene(rtcNewScene(device), rtcReleaseScene);
    Geometry geom(rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE), rtcReleaseGeometry);
    check(device);
    rtcSetSceneFlags(scene.get(), RTC_SCENE_FLAG_ROBUST);
    size_t nv = 0, nt = 0;
    for (const auto& p : polygons) { nv += p.count; nt += p.count - 2; }
    owners.reserve(nt);
    auto vertices = static_cast<float3*>(rtcSetNewGeometryBuffer(geom.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 12, nv));
    auto indices = static_cast<uint3*>(rtcSetNewGeometryBuffer(geom.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, nt));
    static_assert(sizeof(uint3) == 12);
    check(device);
    Distribution groups[8];
    const float3 center = float3(node.request.cell) + 0.5f;
    uint32_t first = 0;
    for (unsigned i = 0; i < polygons.size(); ++i) {
        const auto& p = polygons[i];
        const auto n = inputs[i].normal;
        const auto pos = VisibleNormalIndex8(n), neg = VisibleNormalIndex8(-n);
        for (unsigned j = 0; j < p.count; ++j) vertices[first+j] = p.vertices[j] - center;
        for (unsigned j = 1; j + 1 < p.count; ++j) {
            indices[owners.size()] = uint3(first, first+j, first+j+1);
            owners.push_back(i);
            const double area = VisibilityMaskBake::triangleArea(p, j);
            if (!(area > 0)) continue;
            if (bits & (1u << pos)) groups[pos].push(i, j, area);
            if (neg != pos && (bits & (1u << neg))) groups[neg].push(i, j, area);
        }
        first += p.count;
    }
    rtcSetGeometryUserData(geom.get(), owners.data());
    rtcSetGeometryOccludedFilterFunction(geom.get(), rejectSelf);
    rtcCommitGeometry(geom.get());
    rtcAttachGeometry(scene.get(), geom.get());
    rtcCommitScene(scene.get());
    check(device);

#if !defined(LSV_ARCADE_JOINT)
    std::ofstream out(context.directory / "nodes" / (std::to_string(payload)+".raw"), std::ios::binary);
    out.exceptions(std::ios_base::failbit | std::ios_base::badbit);
    out.write(reinterpret_cast<const char*>(&bits), sizeof(bits));
#endif
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    const auto seed = VisibilityMaskBake::nodeSeed(node.request.cell, node.request.level);
    for (unsigned k = 0; k < 8; ++k) {
        if (!(bits & (1u << k))) continue;
        const auto& group = groups[k];
        if (!(group.area > 0)) throw std::runtime_error("Empty active lobe in joint reference");
        VisibilityMaskBake::Random rng(seed ^ (0x85ebca6bu * (k+1)));
#if defined(LSV_ARCADE_SWEEP)
        // Independent stratification, fixed view and constant angular separation.
        rng.state ^= 0xa6301e71u;
        const float3 view = context.eval[0], light = context.eval[1];
        const float3 axis = dot(view, light) * view;
        std::array<float3, 360> incident{};
        std::array<double, 361> sums{};
        for (unsigned j = 0; j < incident.size(); ++j) {
            const float phi = (M_PI_F / 180.f) * j;
            incident[j] = safeNormalize(axis + std::cos(phi)*(light-axis) + std::sin(phi)*cross(view,light));
        }
#else
        std::array<Point, samples> points{};
        std::array<uint8_t, samples> eval{};
#endif
        for (unsigned s = 0; s < samples; ++s) {
            // Area-stratified, no depth-map or visibility rejection.
            const double target = (s + rng.next()) * (group.area / samples);
            const auto& entry = *std::lower_bound(group.entries.begin(), group.entries.end(), target,
                [](const Entry& e, double t) { return e.total < t; });
            const auto& p = polygons[entry.polygon];
            const float3 a = p.vertices[0] - center;
            const float3 e1 = p.vertices[entry.fan] - p.vertices[0];
            const float3 e2 = p.vertices[entry.fan+1] - p.vertices[0];
            const float root = float(std::sqrt(rng.next()));
            const float v = float(rng.next());
            const float3 o = a + root * ((1.f-v)*e1 + v*e2);
            const float3 shading = inputs[entry.polygon].normal;
            const float3 face = normalize(cross(e1, e2));
            const float3 side = VisibleNormalIndex8(shading) == k ? shading : -shading;
            const float3 oriented = dot(face, side) < 0 ? -face : face;
            auto visible = [&](const float3& d) {
                // All geometry has already been clipped to this unit cell. Two
                // cell edges cover any path to the boundary, even along a diagonal.
                RTCRay ray{o.x,o.y,o.z,1.e-7f, d.x,d.y,d.z,0.f, 2.f,0xffffffffu,entry.polygon,0};
                rtcOccluded1(scene.get(), &ctx, &ray);
                return ray.tfar >= 0.f;
            };
#if defined(LSV_ARCADE_SWEEP)
            const float weight = std::max(0.f, dot(oriented, view));
            if (weight > 0 && visible(view)) {
                sums[0] += weight;
                for (unsigned j = 0; j < incident.size(); ++j)
                    if (visible(incident[j])) sums[j+1] += weight;
            }
#else
            points[s].n = oriented;
            for (unsigned d = 0; d < views; ++d) {
                if (!visible(context.directions[0][d])) continue;
                const uint32_t bit = 1u << (d%32);
                points[s].masks[d/32] |= bit;
                for (unsigned a = 1; a < 5; ++a)
                    if (visible(context.directions[a][d])) points[s].masks[2*a+d/32] |= bit;
            }
            for (unsigned a = 0; a < 4; ++a)
                if (visible(context.eval[a])) eval[s] |= uint8_t(1u << a);
#endif
        }
#if defined(LSV_ARCADE_SWEEP)
        out.write(reinterpret_cast<const char*>(sums.data()), sizeof(sums));
#elif defined(LSV_ARCADE_JOINT)
        archive.record(payload, k, points, eval);
#else
        out.write(reinterpret_cast<const char*>(&points), sizeof(points));
        out.write(reinterpret_cast<const char*>(&eval), sizeof(eval));
#endif
    }
#if !defined(LSV_ARCADE_JOINT)
    out.close();
#endif
    check(device);
}
}
