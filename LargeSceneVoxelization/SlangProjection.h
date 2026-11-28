#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

// Keep the wire format independent of GLM matrix order and vector alignment.
struct alignas(16) SlangProjectionInput {
    float center[4];
    float matrix[3][4]; // Rows of the local-space ellipsoid matrix.
    int32_t cell[4];
};
static_assert(sizeof(SlangProjectionInput) == 80);

class SlangProjection {
public:
    static constexpr uint32_t batchCapacity = 1024;

    explicit SlangProjection(uint32_t sampleFrequency, const std::filesystem::path& shaderPath = {});
    ~SlangProjection();
    SlangProjection(const SlangProjection&) = delete;
    SlangProjection& operator=(const SlangProjection&) = delete;

    void compute(std::span<const SlangProjectionInput> nodes,
                 std::span<std::array<float, 16>> results);

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
