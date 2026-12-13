#pragma once

#include "SceneLoader.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>

namespace PbrtCurveMesh {

enum class Basis { Bezier, BSpline };
enum class Type { Flat, Cylinder, Ribbon };

namespace detail {

using Cubic = std::array<float3, 4>;

inline Cubic bezierSpan(std::span<const float3> points, Basis basis) {
    if (points.size() == 3) {
        const float3 a = basis == Basis::Bezier ? points[0] : (points[0] + points[1]) * 0.5f;
        const float3 b = points[1];
        const float3 c = basis == Basis::Bezier ? points[2] : (points[1] + points[2]) * 0.5f;
        return {a, (a + 2.f * b) / 3.f, (2.f * b + c) / 3.f, c};
    }
    const auto& a = points[0];
    const auto& b = points[1];
    const auto& c = points[2];
    const auto& d = points[3];
    if (basis == Basis::Bezier) return {a, b, c, d};
    return {(a + 4.f * b + c) / 6.f, (2.f * b + c) / 3.f,
            (b + 2.f * c) / 3.f, (b + 4.f * c + d) / 6.f};
}

struct Sample {
    float3 position;
    float u;
};

inline float distanceSquaredToSegment(const float3& p, const float3& a, const float3& b) {
    const float3 edge = b - a;
    const float lengthSquared = glm::dot(edge, edge);
    const float t = lengthSquared > 0.f ? std::clamp(glm::dot(p - a, edge) / lengthSquared, 0.f, 1.f) : 0.f;
    const float3 offset = p - (a + edge * t);
    return glm::dot(offset, offset);
}

inline void sampleSpan(const Cubic& span, float first, float last, float width0, float width1,
                       uint32_t depth, uint32_t minDepth, std::vector<Sample>& samples)
{
    const float width = std::min(glm::mix(width0, width1, first), glm::mix(width0, width1, last));
    const float tolerance = std::max(0.25f * width, 1e-4f);
    const float deviation = std::max(distanceSquaredToSegment(span[1], span[0], span[3]),
                                     distanceSquaredToSegment(span[2], span[0], span[3]));
    constexpr uint32_t maxDepth = 6;
    if ((depth >= minDepth && deviation <= tolerance * tolerance) || depth == maxDepth) {
        if (samples.back().position == span[3]) samples.back().u = last;
        else samples.push_back({span[3], last});
        return;
    }
    const float3 a = (span[0] + span[1]) * 0.5f;
    const float3 b = (span[1] + span[2]) * 0.5f;
    const float3 c = (span[2] + span[3]) * 0.5f;
    const float3 e = (a + b) * 0.5f;
    const float3 f = (b + c) * 0.5f;
    const float3 middle = (e + f) * 0.5f;
    const float time = (first + last) * 0.5f;
    sampleSpan({span[0], a, e, middle}, first, time, width0, width1, depth + 1, minDepth, samples);
    sampleSpan({middle, f, c, span[3]}, time, last, width0, width1, depth + 1, minDepth, samples);
}

inline float3 perpendicular(const float3& tangent) {
    const float3 axis = std::abs(tangent.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
    return safeNormalize(glm::cross(axis, tangent));
}

inline float3 ribbonNormal(std::span<const float3> normals, float u) {
    const float index = u * float(normals.size() - 1);
    const size_t span = std::min(size_t(index), normals.size() - 2);
    const float weight = index - float(span);
    const float3 first = safeNormalize(normals[span]);
    const float3 last = safeNormalize(normals[span + 1]);
    const float cosine = std::clamp(glm::dot(first, last), -1.f, 1.f);
    const float3 inPlane = last - cosine * first;
    if (glm::dot(inPlane, inPlane) < 1e-12f && cosine > 0.f)
        return safeNormalize(glm::mix(first, last, weight));
    const float3 along = glm::dot(inPlane, inPlane) < 1e-12f ? perpendicular(first) : safeNormalize(inPlane);
    const float angle = std::acos(cosine) * weight;
    return std::cos(angle) * first + std::sin(angle) * along;
}

inline float3 tangentAt(std::span<const Sample> samples, size_t index) {
    const auto& position = samples[index].position;
    if (index == 0) return safeNormalize(samples[1].position - position);
    const float3 incoming = safeNormalize(position - samples[index - 1].position);
    if (index + 1 == samples.size()) return incoming;
    const float3 outgoing = safeNormalize(samples[index + 1].position - position);
    const float3 middle = incoming + outgoing;
    return glm::dot(middle, middle) > 1e-12f ? safeNormalize(middle) : outgoing;
}

} // namespace detail

inline MeshGeometry tessellate(std::span<const float3> points, std::span<const float3> normals,
                               Basis basis, Type type, uint32_t degree, float width0, float width1)
{
    if ((degree != 2 && degree != 3) || points.size() <= degree ||
        (basis == Basis::Bezier && (points.size() - 1) % degree != 0))
        throw std::invalid_argument("Invalid PBRT curve degree or control point count");
    if (width0 < 0.f || width1 < 0.f)
        throw std::invalid_argument("PBRT curve widths must be nonnegative");
    const size_t step = basis == Basis::Bezier ? degree : 1;
    const size_t spans = (points.size() - degree - 1) / step + 1;
    if (type == Type::Ribbon && (normals.size() != spans + 1 ||
        std::any_of(normals.begin(), normals.end(), [](const float3& n) { return glm::dot(n, n) == 0.f; })))
        throw std::invalid_argument("PBRT ribbon curves require a nonzero normal at each segment endpoint");

    MeshGeometry mesh;
    if (width0 == 0.f && width1 == 0.f) return mesh;
    std::vector<detail::Sample> samples;
    samples.reserve(spans + 1);
    samples.push_back({detail::bezierSpan(points.first(degree + 1), basis)[0], 0.f});
    for (size_t index = 0; index < spans; ++index) {
        const auto span = detail::bezierSpan(points.subspan(index * step, degree + 1), basis);
        detail::sampleSpan(span, float(index) / float(spans), float(index + 1) / float(spans),
                           width0, width1, 0, type == Type::Ribbon ? 2 : 0, samples);
    }
    if (samples.size() < 2) return mesh;

    constexpr uint32_t tubeSides = 8;
    const uint32_t strands = type == Type::Flat ? 2 : 1;
    const uint32_t sides = type == Type::Cylinder ? tubeSides : 1;
    const uint32_t verticesPerSection = strands * (sides + 1);
    if (samples.size() > UINT32_MAX / verticesPerSection ||
        samples.size() - 1 > UINT32_MAX / (2 * strands * sides))
        throw std::overflow_error("PBRT curve mesh exceeds 32-bit limits");
    mesh.positions.reserve(samples.size() * verticesPerSection);
    mesh.normals.reserve(samples.size() * verticesPerSection);
    mesh.texCoords.reserve(samples.size() * verticesPerSection);
    mesh.triangles.reserve((samples.size() - 1) * strands * 2 * sides);

    float3 side(0.f);
    float previousRadius = 0.f;
    for (size_t index = 0; index < samples.size(); ++index) {
        const auto& sample = samples[index];
        const float3 tangent = detail::tangentAt(samples, index);
        const float3 desiredSide = type == Type::Ribbon
            ? glm::cross(detail::ribbonNormal(normals, sample.u), tangent)
            : side - tangent * glm::dot(side, tangent);
        side = glm::dot(desiredSide, desiredSide) > 1e-12f
            ? safeNormalize(desiredSide) : detail::perpendicular(tangent);
        const float3 secondSide = glm::cross(tangent, side);
        const float radius = glm::mix(width0, width1, sample.u) * 0.5f;
        const uint32_t base = mesh.vertexCount();
        const auto addVertex = [&](const float3& offset, const float3& normal, float v) {
            mesh.positions.push_back(sample.position + radius * offset);
            mesh.normals.push_back(normal);
            mesh.texCoords.emplace_back(sample.u, v);
        };

        if (type == Type::Cylinder) {
            for (uint32_t j = 0; j <= sides; ++j) {
                const float angle = (2.f * M_PI_F / float(sides)) * float(j % sides);
                const float3 radial = std::cos(angle) * side + std::sin(angle) * secondSide;
                addVertex(radial, radial, float(j) / float(sides));
            }
        } else {
            // PBRT flat curves face each incident ray. A fixed pair of crossed
            // strips keeps some coverage from both side directions.
            addVertex(side, secondSide, 0.f);
            addVertex(-side, secondSide, 1.f);
            if (type == Type::Flat) {
                addVertex(secondSide, -side, 0.f);
                addVertex(-secondSide, -side, 1.f);
            }
        }

        if (index > 0) {
            const uint32_t previous = base - verticesPerSection;
            for (uint32_t strand = 0; strand < strands; ++strand)
                for (uint32_t j = 0; j < sides; ++j) {
                    const uint32_t offset = strand * (sides + 1) + j;
                    const uint32_t a = previous + offset;
                    const uint32_t b = base + offset;
                    if (previousRadius > 0.f) mesh.triangles.emplace_back(a, a + 1, b);
                    if (radius > 0.f) mesh.triangles.emplace_back(a + 1, b + 1, b);
                }
        }
        previousRadius = radius;
    }
    return mesh;
}

} // namespace PbrtCurveMesh
