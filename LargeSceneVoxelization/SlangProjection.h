#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace VisibleMaterialFile { struct Data; }
namespace VisibilityMask { struct Data; }

struct alignas(16) SlangClipTriangle {
    float vertices[3][4]; // Finest-level voxel coordinates before clipping.
};
static_assert(sizeof(SlangClipTriangle) == 48);

struct SlangClipCell {
    uint32_t triangleIndex, x, y, z; // Cell coordinates at targetLevel.
};
static_assert(sizeof(SlangClipCell) == 16);

struct alignas(16) SlangClipPolygon {
    float vertices[6][4]; // Positions scaled to targetLevel.
    uint32_t vertexCount; // Zero for a rejected candidate.
    uint32_t padding[3];
};
static_assert(sizeof(SlangClipPolygon) == 112);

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
    float normal[4]; // Geometric normal.
    uint32_t vertexCount;
    uint32_t padding[3];
};
static_assert(sizeof(SlangPolygonInput) == 128);

using SlangPolygonResult = std::array<float, 16>;

struct alignas(16) SlangVisibleNode {
    uint32_t offset, count, seed, padding;
    float cellCenter[4];          // Cell center in xyz, sum of material surface areas in w.
    float directions[8][4]; // Principal normals in xyz and their accumulated areas in w.
    float rasterU[8][4], rasterW[8][4];
};
static_assert(sizeof(SlangVisibleNode) == 416);

struct alignas(16) SlangVisibleSurface {
    float normalArea[4];          // Material shading normal and area.
    float baseColorRoughness[4];
    float metalness;
    uint32_t lobePair;
    uint32_t sortedIndex;         // Node-local index in stable source triangle order for mask sampling.
    uint32_t padding;
    float fanAreas[4];
    // One MaskRay preorder entry per surface. Tree order is independent of the CDF.
    float lower[3];
    uint32_t subtreeSize;
    float upper[3];
    uint32_t polygonIndex;
};
static_assert(sizeof(SlangVisibleSurface) == 96);

struct SlangMaskStats {
    uint32_t candidates, acceptedSamples, activeLobes, invalidLobes;
};
static_assert(sizeof(SlangMaskStats) == 16);

class SlangProjection {
public:
    static constexpr uint32_t clipCapacity = 32768; // Input triangles and candidate/output slots per dispatch.
    static constexpr uint32_t batchCapacity = 1024;
    static constexpr uint32_t polygonCapacity = 16384;
    static constexpr uint32_t visibleWindowCapacity = 16; // Resident depth/owner maps, shared by all windows of a batch.

    explicit SlangProjection(uint32_t sampleFrequency, const std::filesystem::path& shaderPath = {});
    ~SlangProjection();
    SlangProjection(const SlangProjection&) = delete;
    SlangProjection& operator=(const SlangProjection&) = delete;
    bool supportsVisibilityMasks() const;

    void computeClip(std::span<const SlangClipTriangle> triangles, std::span<const SlangClipCell> cells,
                     uint32_t maxDepth, uint32_t targetLevel, std::span<SlangClipPolygon> results);
    void compute(std::span<const SlangProjectionInput> nodes,
                 std::span<std::array<float, 16>> results);
    void computePolygons(std::span<const SlangPolygonRange> ranges, std::span<const SlangPolygonInput> polygons,
                         std::span<SlangPolygonResult> results);
    // Mask sampling uses the batch's ordered, non-overlapping node ranges for its per-polygon CDF scratch.
    void computeVisible(std::span<const SlangVisibleNode> nodes, std::span<const SlangPolygonInput> polygons,
                        std::span<const SlangVisibleSurface> surfaces, std::span<VisibleMaterialFile::Data> materials,
                        std::span<VisibilityMask::Data> masks = {}, std::span<SlangMaskStats> stats = {});

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};
