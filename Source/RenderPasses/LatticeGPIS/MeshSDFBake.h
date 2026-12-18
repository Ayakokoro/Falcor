#pragma once
#include <filesystem>
#include <map>
#include <optional>
#include <string>

namespace MeshSDF
{
inline constexpr double kDefaultPaddingFraction = 0.02;
inline constexpr float kLegacyAcfSplit = .84f;
inline constexpr float kMaxAcfSplit = .99f; // Longest allowed length multiplier is 1 / sqrt(1 - beta) = 10.

/** Read local ACF fit and held-out lag statistics without loading the dense grids. */
std::map<std::string, double> readAcfStats(const std::filesystem::path& path);

struct MaterialOptions
{
    std::optional<int> resolution; // Cells per axis. Default: one material cell per SDF cell (N-1).
    int samplesPerCell = 32;
    std::filesystem::path albedo;  // Optional override for the mesh's shared UV base-color texture.
    std::string layerAxis = "none"; // Optional local position terms: x, y, z, or xyz.
    bool noise = false; // Fit the RGB logit residual covariance after conditioning on geometry.
    std::filesystem::path roughnessMap, metallicMap; // Optional pair of linear scalar maps sharing the albedo UVs.
};

struct LODOptions
{
    float fineAmplitude = 0.f; // A deterministic input mesh has zero prior variance.
    std::optional<float> fineCorrelationLength; // Defaults to two fine SDF spacings.
    std::optional<int> coarseResolution; // SDF nodes per axis in the same world-space domain.
    std::optional<int> coarseMaterialResolution; // Optional independent material cell count.
    bool spatialFit = false; // Fit directional lengths at the same coarse nodes.
    std::string momentFit = "none"; // "gradient" keeps ACF amplitude, "surface" also fits surface value variance.
    bool multiscaleACF = false; // Fit the finite-distance correlation with a gradient-matched pair of kernels.
    int acfRangeCells = 0; // Zero keeps the local fit. Otherwise include pairs up to this many coarse cell widths.
    float acfSplitLimit = kMaxAcfSplit; // Upper bound on the per-node split, shared by both fitting stages.
};

struct BakeOptions
{
    std::optional<MaterialOptions> material;
    std::optional<LODOptions> lod;
    // Export signed distances and the shared area quadrature for scripts/JointGPIS.py.
    bool jointSamples = false;
};

/** Bake a closed mesh as N^3 signed world-distance samples in an OpenVDB float grid named "sdf".
    The cubic domain is centered on the mesh AABB. Padding on each side is a fraction of its longest side.
    The first and last sample lie on the domain bounds. Returns the world-space distance between samples. */
float bake(const std::filesystem::path& mesh, const std::filesystem::path& output, int resolution,
           double paddingFraction = kDefaultPaddingFraction);
float bake(const std::filesystem::path& mesh, const std::filesystem::path& output, int resolution,
           double paddingFraction, const MaterialOptions& material);
float bake(const std::filesystem::path& mesh, const std::filesystem::path& output, int resolution,
           double paddingFraction, const BakeOptions& options);
}
