#pragma once
#include "VoxelizationShared.slang"
#include <algorithm>
#include <bitset>
#include <vector>

namespace Falcor
{
// The two mask words use the same octant order as the tree. Counting the
// lower occupied bits gives a leaf's offset from the first payload in the brick.
inline std::vector<uint3> buildLeafBricks(const std::vector<OctreeNode>& nodes, const std::vector<uint32_t>& levelStart, size_t payloadCount)
{
    static_assert(sizeof(uint3) == 12);
    if (levelStart.size() < 6) return {}; // Depth < 4 keeps the original traversal.
    if (levelStart[0] != 0 || levelStart[1] != 1 || levelStart.back() != nodes.size() ||
        !std::is_sorted(levelStart.begin(), levelStart.end())) return {};
    const size_t depth = levelStart.size() - 2;
    if (levelStart[depth] == levelStart.back()) return {};

    // The traversal indexes bricks by BFS node index. For other layouts or
    // trees with early terminal nodes, keep the ordinary octree traversal.
    for (size_t level = 0; level < depth; ++level)
    {
        size_t nextChild = levelStart[level + 1];
        for (uint32_t i = levelStart[level]; i < levelStart[level + 1]; ++i)
        {
            const auto& node = nodes[i];
            if (node.childMask == 0 || node.childMask > 0xff || node.childBase != nextChild) return {};
            nextChild += std::bitset<8>(node.childMask).count();
        }
        if (nextChild != levelStart[level + 2]) return {};
    }

    const uint32_t firstBrick = levelStart[depth - 2];
    const uint32_t firstGroup = levelStart[depth - 1];
    std::vector<uint3> bricks(firstGroup - firstBrick);
    for (uint32_t b = firstBrick; b < firstGroup; ++b)
    {
        const auto& node = nodes[b];
        uint32_t groupIndex = node.childBase;
        size_t nextPayload = nodes[nodes[groupIndex].childBase].dataIndex;
        uint3 brick(0u, 0u, static_cast<uint32_t>(nextPayload));
        for (uint32_t octant = 0; octant < 8; ++octant)
        {
            if ((node.childMask & (1u << octant)) == 0) continue;
            const auto& group = nodes[groupIndex++];
            brick[octant / 4] |= group.childMask << (8 * (octant % 4));
            const size_t leafCount = std::bitset<8>(group.childMask).count();
            for (size_t i = 0; i < leafCount; ++i)
            {
                const auto& leaf = nodes[group.childBase + i];
                if (leaf.childMask != 0 || leaf.dataIndex != nextPayload || nextPayload >= payloadCount) return {};
                ++nextPayload;
            }
        }
        bricks[b - firstBrick] = brick;
    }
    return bricks;
}
} // namespace Falcor
