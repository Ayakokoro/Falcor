#pragma once
#include "DensityGridUtils.h"

namespace MeshGPISLOD
{
struct Result
{
    openvdb::FloatGrid::Ptr mean, sigma, ell;
};

/** Filter the trilinear mean and stationary prior of a full cubic MeshSDF grid into a coarser spatial GP.
    Both grids span the same world-space endpoints, including for even fine node counts.
    coarseResolution counts coarse nodes per axis; zero selects floor(N/2)+1.
    Outside the surface fitting band, the coarse GP inherits the supplied fine kernel parameters. */
Result fit(const openvdb::FloatGrid& fine, float fineSigma, float fineEll,
           float latticeSpacingInEll = 0.5f, float kernelRadiusInEll = 3.f, int coarseResolution = 0);
}
