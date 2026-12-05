#pragma once
#include "Ellipsoid.h"
#include "OctahedralMap.h"
#include <numeric>
#include <stdexcept>

#define PROJECT_CIRCLE_AREA 2.35619449f

struct VoxelData {
    Ellipsoid ellipsoid;
    OctahedralFunc primitiveProjAreaFunc;
    OctahedralFunc polygonsProjAreaFunc;

    void init() {
        ellipsoid.center = float3(0);
        ellipsoid.B = zeros3x3();
        primitiveProjAreaFunc.init();
        polygonsProjAreaFunc.init();
    }

};
static_assert(sizeof(VoxelData) == 176 && offsetof(VoxelData, primitiveProjAreaFunc) == 48 &&
              offsetof(VoxelData, polygonsProjAreaFunc) == 112);

struct OctreeNode {
    static constexpr uint NoData = UINT32_MAX;
    uint childBase = 0;   // first child index in next BFS level
    uint childMask = 0;   // bits 0-7: valid children
    uint dataIndex = NoData;   // index into gBuffer, or NoData above the baked levels
};

inline size_t firstNodeAtLevel(const std::vector<uint32_t>& levelCounts, uint32_t level) {
    if (level > levelCounts.size()) throw std::runtime_error("Invalid octree payload level.");
    return std::accumulate(levelCounts.begin(), levelCounts.begin() + level, size_t{0});
}

// BFS puts all baked levels in one contiguous suffix; topology stays in BFS order.
inline void allocateBakedPayloads(std::vector<OctreeNode>& nodes, const std::vector<uint32_t>& levelCounts,
                                  uint32_t firstBakedLevel, std::vector<VoxelData>& data) {
    const size_t first = firstNodeAtLevel(levelCounts, firstBakedLevel);
    if (nodes.size() > UINT32_MAX || first > nodes.size())
        throw std::runtime_error("Invalid octree payload size.");
    data.resize(nodes.size() - first);
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodes[i].dataIndex = i < first ? OctreeNode::NoData : uint32_t(i - first);
    }
    for (auto& voxel : data) voxel.init();
}
