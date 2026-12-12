#pragma once
#include "DensityGridUtils.h"

class MeshDistanceField;

namespace MeshMaterial
{
/** Fit RGB albedo to fine surface samples and the rendered SDF mean.
    Material resolution counts cells spanning the SDF's first and last nodes.
    samplesPerCell is an area-stratified target; every positive-area fragment gets a sample.
    layerAxis selects no position (-1), one coordinate (0..2), or all three (3).
    The three-coordinate fit uses the area-weighted position covariance in each
    material cell to regularize slopes along poorly sampled directions. */
openvdb::GridPtrVec bake(
    const MeshDistanceField& mesh,
    const openvdb::FloatGrid& sdf,
    int materialResolution,
    int samplesPerCell,
    const std::filesystem::path& albedoOverride = {},
    int layerAxis = -1
);
} // namespace MeshMaterial
