#pragma once
#include "DensityGridUtils.h"
#include <map>

class MeshDistanceField;

namespace MeshMaterial
{
/** Unnormalized moments of the residual on the original triangle surface.
    weight is world area times the trilinear basis at this node. first and second
    accumulate d and d d^T for d = outward face normal - gradient of the mean.
    valueFirst and valueSecond accumulate -mean and its square in world units. */
struct SurfaceMoments
{
    double weight = 0.;
    openvdb::Vec3d first{0.};
    openvdb::math::Mat3<double> second = openvdb::math::Mat3<double>::zero();
    double valueFirst = 0., valueSecond = 0.;
};
using SurfaceMomentMap = std::map<openvdb::Coord, SurfaceMoments>;

/** Clip and sample geometry cells without a material or texture. Only nodes
    with positive area support are returned. */
SurfaceMomentMap collectSurfaceMoments(const MeshDistanceField& mesh, const openvdb::FloatGrid& mean, int samplesPerCell);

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
