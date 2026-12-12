#pragma once
#include "MeshGPISLOD.h"

namespace MeshSpatial
{
struct Fit
{
    // Symmetric inverse squared correlation lengths, in world units. Off-diagonal order is xy, xz, yz.
    openvdb::Vec3SGrid::Ptr precisionDiag, precisionOff;
};

/** Estimate directional length ratios from fine-minus-coarse gradients. The existing coarse mean,
    amplitude and geometric mean correlation length are retained. */
Fit fit(const openvdb::FloatGrid& fine, const MeshGPISLOD::Result& coarse, float fineSigma, float fineEll);
}
