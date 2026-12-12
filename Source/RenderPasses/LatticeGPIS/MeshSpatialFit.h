#pragma once
#include "MeshGPISLOD.h"

class MeshDistanceField;

namespace MeshSpatial
{
struct Fit
{
    // Symmetric inverse squared correlation lengths, in world units. Off-diagonal order is xy, xz, yz.
    openvdb::Vec3SGrid::Ptr precisionDiag, precisionOff;
    float minEll = 0.f, maxEll = 0.f; // Extrema across fitted principal lengths.
};

/** Estimate directional length ratios from fine-minus-coarse gradients. The existing coarse mean,
    amplitude and geometric mean correlation length are retained. */
Fit fit(const openvdb::FloatGrid& fine, const MeshGPISLOD::Result& coarse, float fineSigma, float fineEll);

/** Match the absolute covariance of fine-minus-mean gradients on the mesh.
    When fitValueVariance is true this also updates coarse.sigma at observed nodes. */
Fit fitMoments(const MeshDistanceField& mesh, MeshGPISLOD::Result& coarse, float fineSpacing,
               float fineSigma, float fineEll, int samplesPerCell, bool fitValueVariance);
}
