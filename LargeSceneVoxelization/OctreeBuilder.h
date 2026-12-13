#pragma once
#include "Types.h"
#include "VoxelData.h"
#include "PolygonGenerator.h"
#include <bit>
#include <iostream>
#include <unordered_set>
#include <vector>

namespace OctreeBuilder {

struct OctreeResult {
    // Connectivity and payloads follow breadth-first order.
    std::vector<OctreeNode> octreeNodes;
    std::vector<VoxelData> gBuffer;
    std::vector<uint32_t> levelNodeCounts;
    uint32_t maxDepth = 0;

    uint32_t totalNodes() const { return static_cast<uint32_t>(octreeNodes.size()); }

    uint32_t findNode(uint64_t key) const {
        const uint32_t level = PolygonGenerator::levelFromKey(key);
        if (level > maxDepth || octreeNodes.empty()) return OctreeNode::NoData;
        const int3 cell = PolygonGenerator::cellFromKey(key);
        if (glm::any(glm::greaterThanEqual(cell, int3(1u << level)))) return OctreeNode::NoData;
        uint32_t index = 0;
        for (uint32_t remaining = level; remaining > 0; --remaining) {
            const uint32_t shift = remaining - 1;
            const uint32_t octant = ((cell.x >> shift) & 1) | (((cell.y >> shift) & 1) << 1) |
                                    (((cell.z >> shift) & 1) << 2);
            const uint32_t bit = 1u << octant;
            const auto& node = octreeNodes[index];
            if (!(node.childMask & bit)) return OctreeNode::NoData;
            index = node.childBase + std::popcount(node.childMask & (bit - 1));
        }
        return index;
    }
};

inline OctreeResult buildFromLeafKeys(
    std::unordered_set<uint64_t> leafKeys, uint32_t maxDepth, uint32_t firstBakedLevel = 0)
{
    OctreeResult result;
    result.maxDepth = maxDepth;
    result.levelNodeCounts.assign(maxDepth + 1, 0);
    {
        std::unordered_set<uint64_t> ancestors;
        for (uint64_t key : leafKeys) {
            int3 cell = PolygonGenerator::cellFromKey(key);
            for (uint32_t level = maxDepth; level > 0; --level) {
                cell /= 2;
                if (!ancestors.insert(PolygonGenerator::makeNodeKey(level - 1, cell)).second) break;
            }
        }

        const size_t totalNodes = leafKeys.size() + ancestors.size();
        if (totalNodes > UINT32_MAX) throw std::runtime_error("Too many occupied octree nodes.");
        result.octreeNodes.resize(totalNodes);
        std::vector<uint64_t> queue;
        queue.reserve(totalNodes);
        if (totalNodes) queue.push_back(PolygonGenerator::makeNodeKey(0, int3(0)));

        for (size_t index = 0; index < queue.size(); ++index) {
            const uint64_t key = queue[index];
            const uint32_t level = PolygonGenerator::levelFromKey(key);
            ++result.levelNodeCounts[level];
            if (level == maxDepth) continue;

            const int3 firstChild = PolygonGenerator::cellFromKey(key) * 2;
            const auto& occupied = level + 1 == maxDepth ? leafKeys : ancestors;
            const uint32_t childBase = static_cast<uint32_t>(queue.size());
            auto& node = result.octreeNodes[index];
            for (uint32_t octant = 0; octant < 8; ++octant) {
                const int3 child = firstChild + int3(octant & 1, (octant >> 1) & 1, (octant >> 2) & 1);
                const uint64_t childKey = PolygonGenerator::makeNodeKey(level + 1, child);
                if (!occupied.contains(childKey)) continue;
                node.childMask |= 1u << octant;
                queue.push_back(childKey);
            }
            if (node.childMask) node.childBase = childBase;
        }
        if (queue.size() != totalNodes) throw std::runtime_error("Invalid occupied octree keys.");
    }
    // Release the temporary keys before allocating the per-node voxel data.
    std::unordered_set<uint64_t>().swap(leafKeys);
    allocateBakedPayloads(result.octreeNodes, result.levelNodeCounts, firstBakedLevel, result.gBuffer);

    std::cout << "  [OctreeBuilder] " << result.totalNodes() << " nodes (";
    for (uint32_t level = 0; level <= maxDepth; ++level) {
        if (level > 0) std::cout << ", ";
        std::cout << "L" << level << "=" << result.levelNodeCounts[level];
    }
    std::cout << ")" << std::endl;
    return result;
}

} // namespace OctreeBuilder
