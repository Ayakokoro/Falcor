#pragma once

#include "Polygon.h"
#include <span>

// Transient, voxel-local acceleration for VBM1. The host builds the same
// preorder tree for CPU traversal and for the Slang surface upload.
namespace MaskRay {

struct Node {
    float3 lower;
    uint32_t size;    // Including this node. A miss skips the whole subtree.
    float3 upper;
    uint32_t polygon; // Original polygon index, independent of sampling order.
};

// Each node owns one polygon, including internal nodes. This keeps the
// traversal stackless with exactly one entry per clipped polygon.
inline void partition(std::span<Node> nodes) {
    if (nodes.size() <= 1) return;
    float3 lo = nodes.front().lower, hi = nodes.front().upper;
    for (const auto& node : nodes) {
        lo = glm::min(lo, node.lower);
        hi = glm::max(hi, node.upper);
    }
    const float3 extent = hi - lo;
    int axis = extent.y > extent.x ? 1 : 0;
    if (extent.z > extent[axis]) axis = 2;
    const auto mid = nodes.size() / 2;
    std::nth_element(nodes.begin(), nodes.begin() + mid, nodes.end(), [axis](const Node& a, const Node& b) {
        return a.lower[axis] + a.upper[axis] < b.lower[axis] + b.upper[axis];
    });
    std::swap(nodes[0], nodes[mid]);
    nodes[0].lower = lo;
    nodes[0].upper = hi;
    nodes[0].size = static_cast<uint32_t>(nodes.size());
    partition(nodes.subspan(1, mid));
    partition(nodes.subspan(mid + 1));
}

inline void build(std::span<const Polygon> polygons, float3 center, std::vector<Node>& nodes) {
    nodes.resize(polygons.size());
    for (uint32_t i = 0; i < polygons.size(); ++i) {
        const auto& p = polygons[i];
        float3 lo = p.count ? p.vertices[0] - center : float3(0);
        float3 hi = lo;
        for (uint32_t j = 1; j < p.count; ++j) {
            const float3 v = p.vertices[j] - center;
            lo = glm::min(lo, v);
            hi = glm::max(hi, v);
        }
        // Conservative boxes only. Never offset the actual triangle planes.
        nodes[i] = {lo - 1.e-6f, 1, hi + 1.e-6f, i};
    }
    // Direct any-hit tests are cheaper than a hierarchy for a few polygons.
    if (nodes.size() > 4) partition(nodes);
}

// The cell is a unit cube. All possible hits are closer than sqrt(3).
// Shear into a ray-aligned frame so both triangles of a fan test the
// same shared edge. No backface culling or absolute triangle-area cutoff.
struct Ray {
    float3 inverse;
    int x, y, z;
    float sx, sy;

    explicit Ray(float3 direction) {
        for (int i = 0; i < 3; ++i)
            inverse[i] = direction[i] == 0.f ? 1.e18f : 1.f / direction[i];
        const float3 a = glm::abs(direction);
        z = a.y > a.x ? 1 : 0;
        if (a.z > a[z]) z = 2;
        x = (z + 1) % 3;
        y = (z + 2) % 3;
        sx = direction[x] * inverse[z];
        sy = direction[y] * inverse[z];
    }

    float3 shear(float3 v) const {
        return {v[x] - sx * v[z], v[y] - sy * v[z], v[z] * inverse[z]};
    }

    static bool hit(float3 a, float3 b, float3 c) {
        const float u = b.x * c.y - b.y * c.x;
        const float v = c.x * a.y - c.y * a.x;
        const float w = a.x * b.y - a.y * b.x;
        if ((u < 0 || v < 0 || w < 0) && (u > 0 || v > 0 || w > 0)) return false;
        const float det = u + v + w;
        if (det == 0.f) return false;
        const float t = (u * a.z + v * b.z + w * c.z) / det;
        return t >= 1.e-7f && t <= 2.f;
    }

    bool visible(std::span<const Node> tree, std::span<const Polygon> polygons,
                 float3 center, float3 origin, uint32_t source) const {
        for (size_t i = 0; i < tree.size();) {
            const auto& node = tree[i];
            if (node.size > 1) {
                const float3 a = (node.lower - origin) * inverse;
                const float3 b = (node.upper - origin) * inverse;
                const float3 lo = glm::min(a, b), hi = glm::max(a, b);
                if (std::max({0.f, lo.x, lo.y, lo.z}) > std::min({2.f, hi.x, hi.y, hi.z})) {
                    i += node.size;
                    continue;
                }
            }
            ++i;
            if (node.polygon == source) continue; // Exclude the entire clipped source fan.
            const auto& p = polygons[node.polygon];
            if (p.count < 3) continue;
            const float3 a = shear((p.vertices[0] - center) - origin);
            float3 b = shear((p.vertices[1] - center) - origin);
            for (uint32_t j = 2; j < p.count; ++j) {
                const float3 c = shear((p.vertices[j] - center) - origin);
                if (hit(a, b, c)) return false;
                b = c;
            }
        }
        return true;
    }
};
} // namespace MaskRay
