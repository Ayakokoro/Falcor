#pragma once
#include "Types.h"
#include "VisibilityMaskFormat.h"

// One bit has the same surface-sample identity in all direction texels.
// This CPU payload is deliberately separate from the GPU-shared VoxelData.
namespace VisibilityMask {

inline float2 octWrap(const float2& p) {
    return float2((1.0f - std::abs(p.y)) * (p.x >= 0.0f ? 1.0f : -1.0f),
                  (1.0f - std::abs(p.x)) * (p.y >= 0.0f ? 1.0f : -1.0f));
}

// Matches MathHelpers.slang::oct_to_ndir_unorm(), including the lower fold.
inline float3 direction(uint32_t index, uint32_t resolution = Resolution) {
    const float2 p = 2.0f * float2((float(index % resolution) + 0.5f) / resolution,
                                  (float(index / resolution) + 0.5f) / resolution) - 1.0f;
    float3 n(p, 1.0f - std::abs(p.x) - std::abs(p.y));
    if (n.z < 0.0f) {
        const float2 wrapped = octWrap(p);
        n.x = wrapped.x;
        n.y = wrapped.y;
    }
    return safeNormalize(n);
}

inline bool directionUV(const float3& n, float2& uv) {
    const float norm = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    if (!(norm > 0.0f) || !std::isfinite(norm)) return false;
    float2 p(n.x / norm, n.y / norm);
    if (n.z < 0.0f) p = octWrap(p);
    uv = glm::clamp(p * 0.5f + 0.5f, float2(0), float2(1));
    return true;
}

// Nearest texel lookup for indexed mask diagnostics.
inline uint32_t directionIndex(const float3& n) {
    float2 uv;
    if (!directionUV(n, uv)) return DirectionCount;
    const uint32_t x = std::min(uint32_t(uv.x * Resolution), Resolution - 1);
    const uint32_t y = std::min(uint32_t(uv.y * Resolution), Resolution - 1);
    return y * Resolution + x;
}

struct Query {
    float value = 1.0f; // Bright fallback, NOT a measurement of full visibility.
    float outgoingSamples = 0;
    bool supported = false;
};

// Caller handles the lobe's incident/outgoing hemisphere and BRDF cosines.
inline Query query(const Data& data, uint32_t compactLobe,
                   uint32_t incidentDirection, uint32_t outgoingDirection) {
    Query result;
    const uint32_t count = data.lobeCount();
    if (compactLobe >= count || incidentDirection >= DirectionCount || outgoingDirection >= DirectionCount ||
        !(data.validLobes() & (1u << compactLobe)))
        return result;
    uint32_t joint = 0;
    for (uint32_t w = 0; w < WordCount; ++w) {
        const uint32_t offset = w * DirectionCount;
        const uint32_t visible = data.masks[offset + outgoingDirection] & lobeBits(compactLobe, count, w);
        result.outgoingSamples += float(countbits(visible));
        joint += countbits(data.masks[offset + incidentDirection] & visible);
    }
    if (result.outgoingSamples == 0) return result;
    result.value = float(joint) / result.outgoingSamples;
    result.supported = true;
    return result;
}

// Bilinear interpolation over the folded octahedral map, matching VisibilityMask.slang.
struct DirectionTaps {
    std::array<uint32_t, 4> indices{};
    std::array<float, 4> weights{};
};

inline DirectionTaps directionTaps(float2 uv) {
    constexpr int last = int(Resolution) - 1;
    const float2 grid = uv * float(Resolution) - 0.5f;
    const int2 base = int2(glm::floor(grid));
    const float2 t = grid - float2(base);
    DirectionTaps taps;
    for (int i = 0; i < 4; ++i) {
        const int dx = i & 1, dy = i >> 1;
        int x = base.x + dx, y = base.y + dy;
        if (x < 0 || x > last) y = last - y;
        x = std::clamp(x, 0, last);
        if (y < 0 || y > last) x = last - x;
        y = std::clamp(y, 0, last);
        taps.indices[i] = uint32_t(y * int(Resolution) + x);
        const float weight = (dx ? t.x : 1.f - t.x) * (dy ? t.y : 1.f - t.y);
        // Multiple taps can fold onto the same texel at a seam.
        int slot = 0;
        while (slot < i && taps.indices[slot] != taps.indices[i]) ++slot;
        taps.weights[slot] += weight;
    }
    return taps;
}

struct FilteredPair {
    std::array<uint32_t, 4 * WordCount> incidentMasks{}, outgoingMasks{};
    std::array<float, 4> outgoingWeights{};
    std::array<std::array<float, 4>, 4> jointWeights{};
    uint32_t lobeCount = 0, validLobes = 0;

    Query query(uint32_t lobe) const {
        if (lobe >= lobeCount || !(validLobes & (1u << lobe))) return {};
        float outgoing = 0, joint = 0;
        for (uint32_t w = 0; w < WordCount; ++w) {
            const uint32_t bits = lobeBits(lobe, lobeCount, w);
            if (!bits) continue;
            for (int j = 0; j < 4; ++j) {
                const uint32_t visible = outgoingMasks[4*w+j] & bits;
                outgoing += outgoingWeights[j] * float(countbits(visible));
                for (int i = 0; i < 4; ++i)
                    joint += jointWeights[i][j] * float(countbits(incidentMasks[4*w+i] & visible));
            }
        }
        if (outgoing <= 1e-12f) return {};
        return {std::clamp(joint / outgoing, 0.f, 1.f), outgoing, true};
    }
};

inline FilteredPair filterPair(const Data& data, const float3& wi, const float3& wo) {
    FilteredPair pair;
    float2 uvI, uvO;
    if (!directionUV(wi, uvI) || !directionUV(wo, uvO)) return pair;
    const auto incident = directionTaps(uvI), outgoing = directionTaps(uvO);
    pair.lobeCount = data.lobeCount();
    pair.validLobes = data.validLobes();
    pair.outgoingWeights = outgoing.weights;
    auto residualI = incident.weights, residualO = outgoing.weights;
    // Couple shared texels first. Identical directions always use the same mask.
    for (int i = 0; i < 4; ++i) {
        for (uint32_t w = 0; w < WordCount; ++w) {
            pair.incidentMasks[w*4+i] = data.masks[w*DirectionCount+incident.indices[i]];
            pair.outgoingMasks[w*4+i] = data.masks[w*DirectionCount+outgoing.indices[i]];
        }
        for (int j = 0; j < 4; ++j) {
            if (incident.indices[i] != outgoing.indices[j]) continue;
            const float shared = std::min(incident.weights[i], outgoing.weights[j]);
            pair.jointWeights[i][j] = shared;
            residualI[i] -= shared;
            residualO[j] -= shared;
        }
    }
    // The remaining incident and outgoing weights are independent.
    const float remaining = residualO[0] + residualO[1] + residualO[2] + residualO[3];
    if (remaining > 1e-12f)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                pair.jointWeights[i][j] += residualI[i] * (residualO[j] / remaining);
    return pair;
}

} // namespace VisibilityMask
