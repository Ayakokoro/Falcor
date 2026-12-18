#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace MoanaWater
{
// The outer osOcean PLY has disconnected strips of waves with nearly
// coincident boundary edges. Match only reverse edges on the upper surface.
// The two vertices keep separate indices and shading normals.
template<class GetVertex, class GetFace>
std::size_t stitchOuterOcean(std::size_t vertexCount, std::size_t triangleCount, GetVertex vertex, GetFace face)
{
    using Index = std::uint32_t;
    struct Edge
    {
        Index a, b;
        std::uint64_t key() const
        {
            return (std::uint64_t(a < b ? a : b) << 32) | (a < b ? b : a);
        }
    };
    auto square = [](float x) { return x * x; };
    auto horizontal = [&](Index i, Index j)
    {
        return square(vertex(i)[0] - vertex(j)[0]) + square(vertex(i)[2] - vertex(j)[2]);
    };

    // Bound the displacement of every corner by a small fraction of its
    // smallest incident triangle altitude. Reject vertical or inverted faces.
    std::vector<float> maxShift2(vertexCount, 0.25f);
    std::vector<Edge> edges;
    edges.reserve(3 * triangleCount);
    for (std::size_t i = 0; i < triangleCount; ++i)
    {
        const auto t = face(i);
        if (t[0] >= vertexCount || t[1] >= vertexCount || t[2] >= vertexCount) return 0;
        const float* a = vertex(t[0]);
        const float* b = vertex(t[1]);
        const float* c = vertex(t[2]);
        const float area = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
        float longest2 = 0.f;
        for (int j = 0; j < 3; ++j)
        {
            Edge e{t[j], t[(j + 1) % 3]};
            edges.push_back(e);
            const float length2 = horizontal(e.a, e.b);
            if (length2 > longest2) longest2 = length2;
        }
        const float limit = area > 0.f && longest2 > 0.f ? 0.01f * square(area) / longest2 : 0.f;
        for (Index v : t)
            if (limit < maxShift2[v]) maxShift2[v] = limit;
    }

    std::sort(edges.begin(), edges.end(), [](Edge a, Edge b) { return a.key() < b.key(); });
    std::vector<Edge> boundary;
    for (std::size_t i = 0; i < edges.size(); ++i)
    {
        Edge e = edges[i];
        if ((i && edges[i - 1].key() == e.key()) || (i + 1 < edges.size() && edges[i + 1].key() == e.key())) continue;
        if (vertex(e.a)[1] > -50.f && vertex(e.b)[1] > -50.f && horizontal(e.a, e.b) >= 100.f)
            boundary.push_back(e);
    }
    auto startX = [&](Edge e) { return vertex(e.a)[0]; };
    std::sort(boundary.begin(), boundary.end(), [&](Edge a, Edge b) { return startX(a) < startX(b); });
    auto compatible = [&](Index a, Index b)
    {
        if (a == b) return true;
        const float h2 = horizontal(a, b);
        const float shift2 = 0.25f * (h2 + square(vertex(a)[1] - vertex(b)[1]));
        return h2 <= 0.04f && shift2 <= maxShift2[a] && shift2 <= maxShift2[b];
    };

    // Require unambiguous reciprocal partners, including at strip junctions.
    constexpr Index none = ~Index(0);
    std::vector<Index> mate(vertexCount, none);
    auto propose = [&](Index i, Index j)
    {
        if (mate[i] == none) mate[i] = j;
        else if (mate[i] != j) mate[i] = i;
    };
    for (Edge e : boundary)
    {
        const float x = vertex(e.b)[0];
        auto it = std::lower_bound(boundary.begin(), boundary.end(), x - 0.2f,
            [&](Edge other, float low) { return startX(other) < low; });
        for (; it != boundary.end() && startX(*it) <= x + 0.2f; ++it)
        {
            if (compatible(e.b, it->a) && compatible(e.a, it->b))
            {
                propose(e.b, it->a);
                propose(e.a, it->b);
            }
        }
    }

    std::size_t pairs = 0;
    for (Index i = 0; i < vertexCount; ++i)
    {
        const Index j = mate[i];
        if (j == none || j <= i || mate[j] != i) continue;
        float* p = vertex(i);
        float* q = vertex(j);
        if (p[0] == q[0] && p[1] == q[1] && p[2] == q[2]) continue;
        for (int axis = 0; axis < 3; ++axis)
            p[axis] = q[axis] = 0.5f * (p[axis] + q[axis]);
        ++pairs;
    }
    return pairs;
}
} // namespace MoanaWater
