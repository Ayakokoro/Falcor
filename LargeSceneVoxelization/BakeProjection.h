#pragma once

#include "VoxelizationCore.h"
#include "BakedMaterialStore.h"
#include "Estimate.h"
#include "ProjectedAreaFile.h"
#if defined(LSV_JOINT_BVH)
#include "JointVisibilityBake.h"
#endif
#if defined(LSV_MASK_BVH)
#include "MaskBVHExperiment.h"
#endif

#include <functional>
#include <iostream>
#include <memory>
#include <span>

// Each analysis worker owns its staging memory. Its material writer and all
// output destinations stay valid until the last batch of the level is flushed.
struct BakeVisibleNode {
    std::span<const VisibleABSDFInput> inputs;
    BakedMaterialStore::Destination material;
    VisibilityMask::Data* mask;
    uint32_t level;
    BakeTiming::Worker* timings;
    VisibleMaterialFile::MirrorWidths mirrorWidths{};
};

class BakeProjectionBatch {
public:
    BakeProjectionBatch(size_t polygonLimit, bool gpuVisible) : gpuVisible(gpuVisible), mPolygonLimit(polygonLimit) {}
    virtual ~BakeProjectionBatch() = default;

    bool deferMaps(size_t polygonCount) {
        if (polygonCount <= mPolygonLimit) return true;
        ++oversized;
        return false;
    }
    virtual void add(VoxelData& voxel, int3 cell, std::span<const Polygon> polygons, const BakeVisibleNode& visible) = 0;
    virtual void flush() = 0;
    const bool gpuVisible;
    size_t projected = 0, batches = 0, oversized = 0;
    size_t visibleNodes = 0, maskNodes = 0, visibleBatches = 0;
    double dispatchSeconds = 0;

private:
    size_t mPolygonLimit;
};

using BakeProjectionFactory = std::function<std::unique_ptr<BakeProjectionBatch>()>;

inline void storeBakedNode(const VoxelizationCore::AnalysisResult& result, VoxelData& voxel,
                           const VoxelizationCore::NodeData& node, BakedMaterialStore::Destination material,
                           VisibilityMask::Data* mask, BakeTiming::Worker* timings, BakeProjectionBatch* deferredBatch,
                           ProjectedAreaFile::Record* totalArea = nullptr) {
    voxel = result.voxelData;
#if defined(LSV_MASK_BVH)
    MaskBVHExperiment::store(material.index, result.visibilityMask);
#endif
#if defined(LSV_JOINT_BVH)
    JointVisibilityBake::sample(result, node, material.index);
#endif
    if (totalArea) {
        static_assert(OCTA_COUNT == ProjectedAreaFile::Record{}.size());
        const auto area = totalProjectedArea(node.polygons);
        std::copy_n(area.coefficients, OCTA_COUNT, totalArea->begin());
    }
    if (result.deferredMaterialInputs.empty()) {
        material.set(result.visibleMaterial);
        if (mask) *mask = result.visibilityMask;
    }
    if (deferredBatch && result.geometricArea > 0.0f) {
        const bool deferMaterial = !result.deferredMaterialInputs.empty();
        deferredBatch->add(voxel, node.request.cell, node.polygons,
                           {result.deferredMaterialInputs, material,
                            deferMaterial ? mask : nullptr, node.request.level, timings, result.mirrorWidths});
    }
}

inline void finishProjectionLevel(std::span<const std::unique_ptr<BakeProjectionBatch>> workers) {
    if (workers.empty()) return;
    size_t projected = 0, batches = 0, oversized = 0;
    size_t visibleNodes = 0, maskNodes = 0, visibleBatches = 0;
    double dispatchSeconds = 0;
    for (const auto& batch : workers) {
        batch->flush();
        projected += batch->projected;
        batches += batch->batches;
        oversized += batch->oversized;
        visibleNodes += batch->visibleNodes;
        maskNodes += batch->maskNodes;
        visibleBatches += batch->visibleBatches;
        dispatchSeconds += batch->dispatchSeconds;
    }
    std::cout << "\n  [Slang] projected " << projected << " nodes in " << batches
              << " batches; " << oversized << " oversized nodes used CPU, dispatch + transfer wall="
              << dispatchSeconds << " s\n";
    if (visibleNodes)
        std::cout << "  [Slang] visible materials=" << visibleNodes << ", visibility masks="
                  << maskNodes << ", visibility batches=" << visibleBatches << '\n';
}
