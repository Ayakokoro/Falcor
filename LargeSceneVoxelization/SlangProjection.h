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

struct SlangPolygonRange {
    uint32_t offset, count;
};
static_assert(sizeof(SlangPolygonRange) == 8);

struct alignas(16) SlangPolygonInput {
    float vertices[6][4]; // Relative to the center of this voxel.
    float normalArea[4]; // Polygon normal in xyz and its original area in w.
    uint32_t vertexCount;
    uint32_t padding[3];
};
static_assert(sizeof(SlangPolygonInput) == 128);

struct SlangPolygonResult {
    std::array<float, 16> visible, total;
};
static_assert(sizeof(SlangPolygonResult) == 32 * sizeof(float));

class SlangProjection {
public:
    static constexpr uint32_t batchCapacity = 1024;
    static constexpr uint32_t polygonCapacity = 16384;

    explicit SlangProjection(uint32_t sampleFrequency, const std::filesystem::path& shaderPath = {});
    ~SlangProjection();
    SlangProjection(const SlangProjection&) = delete;
    SlangProjection& operator=(const SlangProjection&) = delete;

    void compute(std::span<const SlangProjectionInput> nodes,
                 std::span<std::array<float, 16>> results);
    void computePolygons(std::span<const SlangPolygonRange> ranges, std::span<const SlangPolygonInput> polygons,
                         std::span<SlangPolygonResult> results);

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
