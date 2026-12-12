#pragma once
#include "DensityGridUtils.h"

class MeshDistanceField;

namespace MeshMaterial
{
/** Fit RGB albedo to fine surface samples and the trilinear SDF on its native nodes.
    Material resolution counts cells spanning the SDF's first and last nodes.
    samplesPerCell is an area-stratified target; every positive-area fragment gets a sample.
    An optional layerAxis adds the relative position along that axis to the regression. */
openvdb::GridPtrVec bake(
    const MeshDistanceField& mesh,
    const openvdb::FloatGrid& sdf,
    int materialResolution,
    int samplesPerCell,
    const std::filesystem::path& albedoOverride = {},
    int layerAxis = -1
);
} // namespace MeshMaterial
