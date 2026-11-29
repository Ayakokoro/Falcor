#pragma once

#include "Triangle.h"
#include "VoxelData.h"

#include <functional>
#include <iostream>
#include <memory>
#include <span>

// Each analysis worker owns its staging memory. Destinations belong to the
// octree and stay valid until every worker has flushed the current level.
class BakeProjectionBatch {
public:
    explicit BakeProjectionBatch(size_t polygonLimit) : mPolygonLimit(polygonLimit) {}
    virtual ~BakeProjectionBatch() = default;

    bool deferMaps(size_t polygonCount) {
        if (polygonCount <= mPolygonLimit) return true;
        ++oversized;
        return false;
    }
    virtual void add(VoxelData& voxel, int3 cell, std::span<const Polygon> polygons) = 0;
    virtual void flush() = 0;
    size_t projected = 0, batches = 0, oversized = 0;
    double dispatchSeconds = 0;

private:
    size_t mPolygonLimit;
};

using BakeProjectionFactory = std::function<std::unique_ptr<BakeProjectionBatch>()>;

inline void finishProjectionLevel(std::span<const std::unique_ptr<BakeProjectionBatch>> workers) {
    if (workers.empty()) return;
    size_t projected = 0, batches = 0, oversized = 0;
    double dispatchSeconds = 0;
    for (const auto& batch : workers) {
        batch->flush();
        projected += batch->projected;
        batches += batch->batches;
        oversized += batch->oversized;
        dispatchSeconds += batch->dispatchSeconds;
    }
    std::cout << "\n  [Slang] projected " << projected << " nodes in " << batches
              << " batches; " << oversized << " oversized nodes used CPU, dispatch + transfer wall="
              << dispatchSeconds << " s\n";
}
