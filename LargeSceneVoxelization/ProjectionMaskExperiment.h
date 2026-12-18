#pragma once

// Included after the CPU baker's sampling helpers, only in the projection study.
namespace ProjectionMaskExperiment {
using namespace VisibilityMaskBake;
using Mask = VisibilityMask::Data;

// Traverse the valid texels in 2D Morton order before stratifying by rank.
inline const auto& texelOrder() {
    static_assert(PROJ_RES == 64);
    static constexpr auto order = [] {
        std::array<uint16_t, ProjectionMaps::PixelCount> result{};
        for (uint32_t i = 0; i < result.size(); ++i) {
            uint32_t x = 0, y = 0;
            for (int b = 0; b < 6; ++b) {
                x |= ((i >> (2*b)) & 1u) << b;
                y |= ((i >> (2*b+1)) & 1u) << b;
            }
            result[i] = uint16_t(y * PROJ_RES + x);
        }
        return result;
    }();
    return order;
}

inline Mask project(const VisibleABSDF& material, const std::vector<VisibleABSDFInput>& surfaces,
                    const std::vector<uint32_t>& pairs, const ProjectionMaps& views,
                    const std::vector<float3>& directions, const float3& center,
                    MaskBVHExperiment::Cell& bvh, uint32_t seed, uint32_t source,
                    MaskBVHExperiment::Record::Sampling& stats) {
    Mask result;
    result.metadata = source;
    const uint32_t count = result.lobeCount();
    std::vector<uint16_t> pixels;
    for (uint32_t original = 0, k = 0; original < VISIBLE_LOBE_COUNT; ++original) {
        if (!(source & (1u << original))) continue;
        const uint32_t slot = k++;
        const uint32_t begin = 32 * slot / count, desired = 32 * k / count - begin;
        const float3 view = views.directions[original];
        const auto basis = views.bases[original];
        const auto ids = views.idData(original);
        const auto depth = views.depthData(original);
        pixels.clear();
        for (uint16_t pixel : texelOrder()) {
            const uint32_t p = ids[pixel];
            if (p == UINT32_MAX) continue;
            const uint32_t facing = dot(surfaces[p].normal, view) >= 0 ? pairs[p] & 15u : pairs[p] >> 4;
            if (facing == original) pixels.push_back(pixel);
        }
        const uint32_t n = uint32_t(pixels.size());
        stats.pixels += n;
        stats.shortLists += n < desired;
        if (!n) { ++stats.empty; continue; }
        uint32_t front = 0;
        for (uint32_t d = 0; d < 16; ++d)
            if (dot(material.lobes[original].normal, directions[d]) > 1.e-5f) front |= 1u << d;
        Random rng(seed ^ (0x85ebca6bu * (original + 1)) ^ 0x95d2e1adu);
        std::array<uint32_t, 32> signatures{};
        uint32_t accepted = 0, tried = 0;
        const auto test = [&](uint16_t pixel) {
            const float u = (float(pixel % PROJ_RES) + 0.5f) * PROJ_PIXEL_SIZE - PROJ_HALF_SIZE;
            const float v = (float(pixel / PROJ_RES) + 0.5f) * PROJ_PIXEL_SIZE - PROJ_HALF_SIZE;
            // rasterizeDepth stores -dot(vertex-center, view).
            const float3 point = center + (u * basis.u + v * basis.w - depth[pixel] * view);
            const uint32_t signature = bvh.signature(point, ids[pixel]);
            ++tried;
            if (signature & front) signatures[accepted++] = signature;
            else ++stats.rejected;
        };
        // Sample distinct texels, with a random phase shared by the strata.
        const double phase = rng.next();
        const uint32_t strata = std::min(n, desired);
        for (uint32_t j = 0; j < strata; ++j) {
            const uint32_t rank = uint32_t((j + phase) * n / strata);
            test(pixels[rank]);
            pixels[rank] = UINT16_MAX;
        }
        if (accepted < desired && n > strata) {
            // Only examine unused pixels for replacements. Do not borrow area
            // points, even for fully hidden lobes.
            pixels.erase(std::remove(pixels.begin(), pixels.end(), UINT16_MAX), pixels.end());
            while (accepted < desired && !pixels.empty() && tried < desired * AttemptsPerSample) {
                const size_t index = size_t(rng.next() * pixels.size());
                test(pixels[index]);
                pixels[index] = pixels.back();
                pixels.pop_back();
            }
        }
        stats.tested += tried;
        if (!accepted || (accepted < desired && tried < n)) continue;
        // Tiny projected fragments: cycle over the accepted centers uniformly.
        // Count all reused slots separately so sample diversity stays observable.
        const uint32_t offset = uint32_t(rng.next() * accepted);
        stats.repeats += desired - accepted;
        stats.accepted += desired;
        result.metadata |= 1u << (slot + 8);
        for (uint32_t j = 0; j < desired; ++j) {
            const auto sig = signatures[(offset + j) % accepted];
            for (uint32_t d = 0; d < 16; ++d)
                if (sig & (1u << d)) result.masks[d] |= 1u << (begin + j);
        }
    }
    return result;
}

// Reuse the exact A/B signatures. One slot out of every four comes from A.
// This keeps exactly 8 area slots per complete voxel even for uneven groups.
inline Mask mix(const Mask& area, const Mask& projected, uint32_t seed,
                MaskBVHExperiment::Record::Sampling& stats) {
    const uint32_t phase = uint32_t(Random(seed ^ 0x5a5d162fu).next() * 4);
    stats.areaBits = 0x11111111u << phase;
    Mask result;
    result.metadata = area.metadata & projected.metadata;
    uint32_t valid = 0;
    for (uint32_t k = 0; k < result.lobeCount(); ++k)
        if (result.validLobes() & (1u << k)) valid |= VisibilityMask::lobeBits(k, result.lobeCount());
    for (uint32_t d = 0; d < 16; ++d)
        result.masks[d] = valid & ((stats.areaBits & area.masks[d]) | (~stats.areaBits & projected.masks[d]));
    return result;
}
}
