#pragma once

// CPU-only sidecar for the BVH prefix study. Never part of a VBM1 file.
#if !defined(LSV_MASK_BVH) || !defined(LSV_MASK_PROJECTION)
#error This diagnostic extends the area control of the projection experiment.
#endif
#include <array>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include "Types.h"

namespace MaskDensityStudy {
constexpr uint32_t capacity = 8192;
struct Row {
    std::array<uint16_t, capacity> signatures;
    std::array<float3, capacity> normals;
    std::array<uint32_t, 8> counts;
    uint32_t polygons;
    void reset(uint32_t n) {
        polygons = n;
        counts.fill(0);
        signatures.fill(0);
        normals.fill(float3(0.f));
    }
};
inline thread_local Row row;

// Called with the mask experiment's output lock held.
inline void store(uint32_t index) {
    static_assert(sizeof(float3)==12);
    struct Output {
        std::ofstream signatures, normals, counts, polygons;
        Output() {
            std::filesystem::path dir(std::getenv("LSV_MASK_BVH_DIR"));
            for (auto* f : {&signatures, &normals, &counts, &polygons})
                f->exceptions(std::ios_base::badbit | std::ios_base::failbit);
            signatures.open(dir/"accepted.bin", std::ios::binary);
            normals.open(dir/"normal.bin", std::ios::binary);
            counts.open(dir/"count.bin", std::ios::binary);
            polygons.open(dir/"polys.bin", std::ios::binary);
        }
    };
    static Output out;
    auto write = [index](std::ofstream& file, const auto& block) {
        file.seekp(std::streamoff(index) * sizeof(block));
        file.write(reinterpret_cast<const char*>(&block), sizeof(block));
    };
    write(out.signatures, row.signatures);
    write(out.normals, row.normals);
    write(out.counts, row.counts);
    write(out.polygons, row.polygons);
}
}
