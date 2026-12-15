#pragma once
#include "MeshGPISLOD.h"
#include "MeshSDFBake.h"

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

/** Fit a two-scale ACF with the supplied amplitude and precision held fixed.
    The returned grid stores beta in [0, splitLimit]. The independent components have
    variance fractions (2/7, 5/7) and precisions ((1+2.5 beta) Q, (1-beta) Q).
    Their weighted precision is Q, retaining the local stationary gradient covariance.
    A positive rangeCells adds near-surface voxel and separated zero-crossing pairs. */
openvdb::FloatGrid::Ptr fitMultiscale(const openvdb::FloatGrid& fine, const MeshGPISLOD::Result& coarse,
                                    const Fit& spatial, float fineSigma, float fineEll, int rangeCells = 0,
                                    float splitLimit = MeshSDF::kMaxAcfSplit);
}
