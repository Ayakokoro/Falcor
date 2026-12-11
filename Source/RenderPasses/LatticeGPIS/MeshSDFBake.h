#pragma once
#include <filesystem>

namespace MeshSDF
{
inline constexpr double kDefaultPaddingFraction = 0.02;

/** Bake a closed mesh as N^3 signed world-distance samples in an OpenVDB float grid named "sdf".
    The cubic domain is centered on the mesh AABB. Padding on each side is a fraction of its longest side.
    The first and last sample lie on the domain bounds. Returns the world-space distance between samples. */
float bake(const std::filesystem::path& mesh, const std::filesystem::path& output, int resolution,
           double paddingFraction = kDefaultPaddingFraction);
}
