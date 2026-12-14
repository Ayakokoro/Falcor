#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Integer-only VBM1 payload shared by the standalone baker and the renderer.
// Keep GLM/Types.h out of this header: Falcor uses its own math types and C++17.
namespace VisibilityMask {

#ifndef LSV_MASK_RESOLUTION
#define LSV_MASK_RESOLUTION 4
#endif
constexpr uint32_t Resolution = LSV_MASK_RESOLUTION;
static_assert(Resolution == 4 || Resolution == 8, "Direction sets support at most 64 bits.");
constexpr uint32_t DirectionCount = Resolution * Resolution;
// Optional ablation. Extra 4x4 views select the samples, only the fine views are serialized.
#if defined(LSV_MASK_PAIRED)
static_assert(Resolution == 8);
constexpr uint32_t SelectionOffset = DirectionCount;
constexpr uint32_t SelectionCount = 16;
#else
constexpr uint32_t SelectionOffset = 0;
constexpr uint32_t SelectionCount = DirectionCount;
#endif
constexpr uint32_t ProjectionCount = SelectionOffset + SelectionCount;
#ifndef LSV_MASK_SAMPLES
#define LSV_MASK_SAMPLES 32
#endif
constexpr uint32_t SampleCount = LSV_MASK_SAMPLES;
static_assert(SampleCount == 32 || SampleCount == 128 || SampleCount == 512);
constexpr uint32_t WordCount = SampleCount / 32;
constexpr uint32_t MaxLobes = 8;
constexpr uint32_t WordsPerRecord = DirectionCount * WordCount + 1;
static_assert(DirectionCount * WordCount <= 256, "Per-lobe GPU scratch would exceed the supported size.");

struct Data {
    // One bit has the same surface-sample identity in all direction texels.
    // Consecutive groups of 32 samples, each group contains every direction.
    std::array<uint32_t, DirectionCount * WordCount> masks{};
    // Bits 0..7: original ABSDF valid-lobe mask (ascending compaction order).
    // Bits 8..15: fully sampled lobes, indexed AFTER compaction. Rest: zero.
    uint32_t metadata = 0;

    uint32_t sourceLobes() const { return metadata & 0xffu; }
    uint32_t lobeCount() const {
        uint32_t bits = sourceLobes(), count = 0;
        for (; bits; bits &= bits - 1) ++count;
        return count;
    }
    uint32_t validLobes() const { return (metadata >> 8) & 0xffu; }
};
static_assert(sizeof(Data) == WordsPerRecord * sizeof(uint32_t));
static_assert(offsetof(Data, metadata) == DirectionCount * WordCount * 4 && std::is_trivially_copyable_v<Data>);

inline uint32_t lobeBits(uint32_t compactLobe, uint32_t lobeCount, uint32_t word = 0) {
    if (lobeCount == 0 || lobeCount > MaxLobes || compactLobe >= lobeCount || word >= WordCount)
        return 0;
    const uint32_t first = word * 32;
    const uint32_t begin = SampleCount * compactLobe / lobeCount;
    const uint32_t end = SampleCount * (compactLobe + 1) / lobeCount;
    if (begin >= first + 32 || end <= first) return 0;
    const uint32_t lo = begin > first ? begin-first : 0;
    const uint32_t hi = end < first + 32 ? end-first : 32;
    return (0xffffffffu >> (32 - (hi - lo))) << lo;
}

} // namespace VisibilityMask
