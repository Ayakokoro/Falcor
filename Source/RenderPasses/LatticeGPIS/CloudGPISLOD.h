#pragma once
#include "DensityGridUtils.h"

namespace CloudGPISLOD
{
// Relative to the fine prior. Calibration and rendering share a single lattice.
constexpr float kMinLengthRatio = .5f;
constexpr float kMaxLengthRatio = 2.f;
constexpr float kMinSpacingRatio = .5f * kMinLengthRatio;

struct Options
{
    int fineResolution = 512;
    int coarseResolution = 64;
    float sigma = .095f;
    float ell = .045f;
    float extinctionScale = 3.5f;
    int transmissionSamples = 64; // Paired realizations per local line. Zero omits calibration.
};

/** All grids cover the same world-space cube. Fine, point and average store
    means for the fine prior. Mean, sigma and ell form the fitted coarse GP.
    Precision is in inverse squared world units, off-diagonal order xy, xz, yz. */
struct Result
{
    openvdb::FloatGrid::Ptr fine, point, average, mean, sigma, ell;
    // Independently calibrated means for the fitted directional and fixed prior kernels.
    openvdb::FloatGrid::Ptr calibrated, averageCalibrated;
    openvdb::Vec3SGrid::Ptr precisionDiag, precisionOff;
    Falcor::AABB densityBounds;
};

Result fit(const openvdb::FloatGrid& density, const Options& options);
} // namespace CloudGPISLOD
