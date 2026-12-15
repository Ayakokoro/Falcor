#pragma once
#include "DensityGridUtils.h"
#include <vector>

namespace MeshSpatial
{
/** Normalized residual correlation over co-registered axial rays in a local
    patch. The coarse nodes identify the two fitted parameters. The distance
    is the mean separation of the actual training samples in world units. */
struct AcfPair
{
    openvdb::Coord a, b;
    int axis;
    bool surface;
    double distance, target, validationTarget;
    int count, validationCount;
};

std::vector<AcfPair> collectAcfPairs(const openvdb::FloatGrid& fine, const openvdb::FloatGrid& mean,
                                     float fineSigma, float fineEll, int rangeCells);
}
