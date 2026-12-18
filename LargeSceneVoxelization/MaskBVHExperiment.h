#pragma once

// Experimental CPU mask ablation, compiled only with LSV_MASK_BVH.
// Decouple the occlusion query from the original surface point selection.
#include "VisibilityMask.h"
#include "Polygon.h"
#include <embree3/rtcore.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#if defined(LSV_MASK_DENSITY)
#include "MaskDensityStudy.h"
#endif

namespace MaskBVHExperiment {
using Mask = VisibilityMask::Data;
static_assert(VisibilityMask::DirectionCount == 16 && VisibilityMask::SampleCount == 32 &&
              VisibilityMask::SelectionOffset == 0 && sizeof(Mask) == 68);

struct Record {
    Mask paired;
    Mask full;
#if defined(LSV_MASK_PROJECTION)
    // Offline diagnostics only. These words are never serialized into a VBM1.
    struct Sampling {
        uint32_t areaBits = 0, pixels = 0, empty = 0, shortLists = 0;
        uint32_t tested = 0, rejected = 0, accepted = 0, repeats = 0;
    } sampling;
#endif
    bool done = false;
};

// The CPU analyzer and storeBakedNode run consecutively on the same worker.
inline thread_local Record pending;

// Output in payload order, independent of the tile scheduler.
inline void store(uint32_t index, const Mask& raster) {
    struct Files {
        std::mutex mutex;
        std::ofstream paired, full;
#if defined(LSV_MASK_PROJECTION)
        std::ofstream selection;
#endif
        std::vector<uint8_t> present;
        Files() {
            auto dir = std::getenv("LSV_MASK_BVH_DIR");
            if (!dir || !*dir) throw std::runtime_error("Missing LSV_MASK_BVH_DIR");
            paired.exceptions(std::ios_base::badbit | std::ios_base::failbit);
            full.exceptions(std::ios_base::badbit | std::ios_base::failbit);
            paired.open(std::filesystem::path(dir) / "paired.bin", std::ios::binary);
            full.open(std::filesystem::path(dir) / "full.bin", std::ios::binary);
#if defined(LSV_MASK_PROJECTION)
            selection.exceptions(std::ios_base::badbit | std::ios_base::failbit);
            selection.open(std::filesystem::path(dir) / "selection.bin", std::ios::binary);
#endif
        }
    };
    static Files files;
    if (!pending.done ||
#if defined(LSV_MASK_PROJECTION)
        pending.paired.sourceLobes() != raster.sourceLobes() ||
#else
        pending.paired.metadata != raster.metadata ||
#endif
        pending.full.sourceLobes() != raster.sourceLobes())
        throw std::runtime_error("Mask experiment requires synchronous CPU material and mask baking");
    std::lock_guard lock(files.mutex);
    if (files.present.size() <= index) files.present.resize(index + 1);
    if (files.present[index]) throw std::runtime_error("Duplicate mask experiment payload");
    files.present[index] = 1;
#if defined(LSV_MASK_DENSITY)
    MaskDensityStudy::store(index);
#endif
    auto write = [&](std::ofstream& f, const Mask& m) {
        f.seekp(std::streamoff(index) * sizeof(m));
        f.write(reinterpret_cast<const char*>(&m), sizeof(m));
    };
    write(files.paired, pending.paired);
    write(files.full, pending.full);
#if defined(LSV_MASK_PROJECTION)
    const auto& s = pending.sampling;
    static_assert(sizeof(s) == 32);
    files.selection.seekp(std::streamoff(index) * sizeof(s));
    files.selection.write(reinterpret_cast<const char*>(&s), sizeof(s));
#endif
    pending.done = false;
}

class Cell {
    struct Device {
        RTCDevice h = rtcNewDevice("threads=1");
        Device() { if (!h) throw std::runtime_error("Cannot create Embree device"); }
        ~Device() { rtcReleaseDevice(h); }
    };
    static RTCDevice device() { static Device d; return d.h; }
    static void check() {
        if (rtcGetDeviceError(device()) != RTC_ERROR_NONE) throw std::runtime_error("Embree mask error");
    }
    static void rejectSelf(const RTCFilterFunctionNArguments* args) {
        const auto owners = static_cast<const uint32_t*>(args->geometryUserPtr);
        for (uint32_t i = 0; i < args->N; ++i)
            if (args->valid[i] && owners[RTCHitN_primID(args->hit, args->N, i)] == RTCRayN_id(args->ray, args->N, i))
                args->valid[i] = 0;
    }
    std::vector<uint32_t> owners;
    std::unique_ptr<RTCSceneTy, decltype(&rtcReleaseScene)> scene{rtcNewScene(device()), rtcReleaseScene};
    RTCIntersectContext context;
    float3 center;
    const std::vector<float3>& directions;

public:
    Cell(const std::vector<Polygon>& p, float3 origin, const std::vector<float3>& dirs)
        : center(origin), directions(dirs) {
        using Geometry = std::unique_ptr<RTCGeometryTy, decltype(&rtcReleaseGeometry)>;
        Geometry geom(rtcNewGeometry(device(), RTC_GEOMETRY_TYPE_TRIANGLE), rtcReleaseGeometry);
        check();
        rtcSetSceneFlags(scene.get(), RTC_SCENE_FLAG_ROBUST);
        size_t nv = 0, nt = 0;
        for (const auto& poly : p) { nv += poly.count; nt += poly.count-2; }
        static_assert(sizeof(float3) == 12 && sizeof(uint3) == 12);
        auto vertices = static_cast<float3*>(rtcSetNewGeometryBuffer(geom.get(), RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, 12, nv));
        auto indices = static_cast<uint3*>(rtcSetNewGeometryBuffer(geom.get(), RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, nt));
        check();
        owners.reserve(nt);
        uint32_t first = 0;
        for (uint32_t i = 0; i < p.size(); ++i) {
            for (uint32_t j = 0; j < p[i].count; ++j)
                vertices[first+j] = p[i].vertices[j] - center;
            for (uint32_t j = 1; j+1 < p[i].count; ++j) {
                indices[owners.size()] = uint3(first, first+j, first+j+1);
                owners.push_back(i);
            }
            first += p[i].count;
        }
        rtcSetGeometryUserData(geom.get(), owners.data());
        rtcSetGeometryOccludedFilterFunction(geom.get(), rejectSelf);
        rtcCommitGeometry(geom.get());
        rtcAttachGeometry(scene.get(), geom.get());
        rtcCommitScene(scene.get());
        rtcInitIntersectContext(&context);
        check();
    }

    // Same point (including FP32 grid-coordinate rounding) and directions as
    // the raster query. Only intersections within this clipped cell can occur.
    uint32_t signature(const float3& point, uint32_t source) {
        const float3 o = point - center;
        uint32_t result = 0;
        for (uint32_t i = 0; i < VisibilityMask::DirectionCount; ++i) {
            const auto& d = directions[i];
            RTCRay ray{o.x,o.y,o.z,1.e-7f, d.x,d.y,d.z,0.f, 2.f,0xffffffffu,source,0};
            rtcOccluded1(scene.get(), &context, &ray);
            if (ray.tfar >= 0) result |= 1u << i;
        }
        return result;
    }
};
}
