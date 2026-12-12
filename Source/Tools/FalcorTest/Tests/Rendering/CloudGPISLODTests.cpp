#include "Testing/UnitTest.h"
#include "CloudGPISLOD.h"
#include <cmath>
#include <limits>

namespace Falcor
{
namespace
{
using Coord = openvdb::Coord;
using V3 = openvdb::Vec3d;

CloudGPISLOD::Options cloudOptions()
{
    CloudGPISLOD::Options o;
    o.fineResolution = 49;
    o.coarseResolution = 9;
    o.sigma = .075f;
    o.ell = .125f;
    o.extinctionScale = 2.f;
    o.transmissionSamples = 8;
    return o;
}

openvdb::FloatGrid::Ptr cloudDensity(int tilt)
{
    openvdb::initialize();
    auto grid = openvdb::FloatGrid::create(0.f);
    grid->setGridClass(openvdb::GRID_FOG_VOLUME);
    auto transform = openvdb::math::Transform::createLinearTransform(1. / 32.);
    transform->postTranslate(V3(-2., .5, .25));
    grid->setTransform(transform);
    // One interpolation halo on either side gives 48 fine cells. The tilted
    // stripes complete a period per coarse cell along either horizontal axis.
    const openvdb::CoordBBox box(Coord(-23), Coord(23));
    auto write = grid->getAccessor();
    for (auto it = box.begin(); it; ++it)
    {
        const int phase = (*it).x() + tilt * (*it).y();
        write.setValue(*it, tilt ? float(1. + .8 * std::cos(phase * std::acos(-1.) / 3.)) : .75f);
    }
    return grid;
}

// Even a uniform cloud has a transition to vacuum at its boundary. Verify
// the global minimum against the stored tensors, including those edge nodes.
double shortestLength(const CloudGPISLOD::Result& r, double fineEll)
{
    using M3 = openvdb::math::Mat3<double>;
    double largest = 1. / (fineEll * fineEll);
    const auto box = r.mean->evalActiveVoxelBoundingBox();
    for (auto it = box.begin(); it; ++it)
    {
        const V3 d(r.precisionDiag->tree().getValue(*it)), c(r.precisionOff->tree().getValue(*it));
        M3 q(d.x(), c.x(), c.y(), c.x(), d.y(), c.z(), c.y(), c.z(), d.z()), frame;
        V3 eigen;
        if (!openvdb::math::diagonalizeSymmetricMatrix(q, frame, eigen)) return 0.;
        for (int i = 0; i < 3; ++i) largest = std::max(largest, eigen[i]);
    }
    return 1. / std::sqrt(largest);
}
} // namespace

CPU_TEST(CloudGPISLODUniformPrior)
{
    const auto o = cloudOptions();
    const auto density = cloudDensity(0);
    const auto r = CloudGPISLOD::fit(*density, o);
    const openvdb::CoordBBox fineBox(Coord(0), Coord(o.fineResolution - 1));
    const openvdb::CoordBBox box(Coord(0), Coord(o.coarseResolution - 1));
    ASSERT_TRUE(r.fine && r.mean && r.point && r.average && r.sigma && r.ell && r.precisionDiag && r.precisionOff);
    ASSERT_TRUE(r.calibrated && r.averageCalibrated);
    EXPECT_EQ(r.fine->metaValue<float>("cloud.latticeSpacing"), .5f * r.fine->metaValue<float>("cloud.minEll"));
    EXPECT_LT(std::abs(r.fine->metaValue<float>("cloud.minEll") - shortestLength(r, o.ell)), 1.e-6);
    EXPECT_EQ(r.averageCalibrated->getName(), "average_calibrated_L1");
    EXPECT_TRUE(r.fine->evalActiveVoxelBoundingBox() == fineBox);
    EXPECT_EQ(r.fine->activeVoxelCount(), fineBox.volume());
    EXPECT_TRUE(r.mean->evalActiveVoxelBoundingBox() == box);
    for (auto& g : openvdb::GridPtrVec{r.point, r.average, r.mean, r.sigma, r.ell, r.precisionDiag, r.precisionOff,
                                     r.calibrated, r.averageCalibrated})
    {
        EXPECT_TRUE(g->transform() == r.mean->transform());
        EXPECT_TRUE(g->evalActiveVoxelBoundingBox() == box);
        EXPECT_EQ(g->activeVoxelCount(), box.volume());
    }
    EXPECT_LT((r.fine->indexToWorld(fineBox.min()) - r.mean->indexToWorld(box.min())).length(), 1.e-6);
    EXPECT_LT((r.fine->indexToWorld(fineBox.max()) - r.mean->indexToWorld(box.max())).length(), 1.e-6);
    const Coord center(o.coarseResolution / 2);
    EXPECT_LT((r.mean->indexToWorld(center) - density->indexToWorld(Coord(0))).length(), 1.e-6);

    // Forward-evaluate the extinction relation, independent of the baker's inverse.
    const float mu = r.fine->tree().getValue(Coord(o.fineResolution / 2));
    const double u = double(mu) / o.sigma;
    const double extinction = std::exp(-.5 * u * u) / (std::acos(-1.) * o.ell * std::erfc(-u / std::sqrt(2.)));
    EXPECT_LT(std::abs(extinction - .75 * o.extinctionScale), 1.e-4);
    for (const auto& grid : {r.point, r.average, r.mean, r.calibrated, r.averageCalibrated})
        EXPECT_LT(std::abs(grid->tree().getValue(center) - mu), 1.e-5f);
    EXPECT_LT(std::abs(r.sigma->tree().getValue(center) - o.sigma), 1.e-5f);
    EXPECT_LT(std::abs(r.ell->tree().getValue(center) - o.ell), 1.e-5f);
    const double ell2 = double(o.ell) * o.ell;
    EXPECT_LT((V3(r.precisionDiag->tree().getValue(center)) * ell2 - V3(1.)).length(), 1.e-4);
    EXPECT_LT(V3(r.precisionOff->tree().getValue(center)).length() * ell2, 1.e-5);
}

CPU_TEST(CloudGPISLODObliqueStripes)
{
    const auto o = cloudOptions();
    for (const int tilt : {1, -1})
    {
        const auto r = CloudGPISLOD::fit(*cloudDensity(tilt), o);
        EXPECT_LT(std::abs(r.fine->metaValue<float>("cloud.latticeSpacing") - .5 * shortestLength(r, o.ell)), 1.e-6);
        const Coord center(o.coarseResolution / 2);
        // Point sampling aliases the dense crests into a constant. Filtering
        // lowers extinction, hence raises the mean, and retains residual energy.
        EXPECT_GT(r.average->tree().getValue(center), r.point->tree().getValue(center) + .001f);
        EXPECT_GT(r.sigma->tree().getValue(center), o.sigma + 1.e-5f);
        // The shortest correlation length is across the stripes. Reflecting the
        // stripes in Y reverses the xy precision, even with equal diagonal entries.
        const double ell = r.ell->tree().getValue(center);
        EXPECT_GT(tilt * r.precisionOff->tree().getValue(center).x() * ell * ell, .001);

        const auto box = r.mean->evalActiveVoxelBoundingBox();
        for (auto it = box.begin(); it; ++it)
        {
            const V3 d(r.precisionDiag->tree().getValue(*it)), c(r.precisionOff->tree().getValue(*it));
            const double minor = d.x() * d.y() - c.x() * c.x();
            const double det = minor * d.z() + 2. * c.x() * c.y() * c.z() - d.x() * c.z() * c.z() - d.y() * c.y() * c.y();
            EXPECT_TRUE(d.x() > 0. && minor > 0. && std::isfinite(det) && det > 0.);
        }
    }
}

CPU_TEST(CloudGPISLODVacuum)
{
    openvdb::initialize();
    auto o = cloudOptions();
    o.fineResolution = 32;
    o.coarseResolution = 6;
    auto density = openvdb::FloatGrid::create(0.f);
    density->setTransform(openvdb::math::Transform::createLinearTransform(1. / 32.));
    density->setGridClass(openvdb::GRID_FOG_VOLUME);
    density->fill(openvdb::CoordBBox(Coord(-15, -2, -2), Coord(15, 2, 2)), 1.f);
    const auto r = CloudGPISLOD::fit(*density, o);
    ASSERT_TRUE(r.calibrated && r.averageCalibrated);
    // A thin cloud leaves a wide vacuum on all four sides of the padded cube.
    const Coord p(3, 0, 0);
    EXPECT_LT(std::abs(r.fine->tree().getValue(Coord(16, 0, 0)) - 5.f * o.sigma), 1.e-5f);
    for (const auto& grid : {r.point, r.average, r.mean, r.calibrated})
        EXPECT_LT(std::abs(grid->tree().getValue(p) - 5.f * o.sigma), 1.e-5f);
    // The fixed-prior shader uses an exact sentinel to disable noise in vacuum.
    const auto box = r.average->evalActiveVoxelBoundingBox();
    for (auto it = box.begin(); it; ++it)
    {
        const float adjusted = r.averageCalibrated->tree().getValue(*it);
        if (r.average->tree().getValue(*it) == 5.f * o.sigma)
            EXPECT_EQ(adjusted, 5.f * o.sigma);
        else
            EXPECT_LT(adjusted, 5.f * o.sigma);
    }
    EXPECT_EQ(r.sigma->tree().getValue(p), 0.f);
    EXPECT_GT(r.ell->tree().getValue(p), 0.f);
    EXPECT_LT((r.fine->indexToWorld(Coord(31)) - r.mean->indexToWorld(Coord(5))).length(), 1.e-6);
}

CPU_TEST(CloudGPISLODTransmission)
{
    auto o = cloudOptions();
    auto grid = cloudDensity(1);
    const auto calibrated = CloudGPISLOD::fit(*grid, o);
    o.transmissionSamples = 0;
    const auto base = CloudGPISLOD::fit(*grid, o);
    ASSERT_TRUE(calibrated.calibrated && !base.calibrated);
    ASSERT_TRUE(calibrated.averageCalibrated && !base.averageCalibrated);
    EXPECT_EQ(calibrated.calibrated->metaValue<int32_t>("gpis.spatialVersion"), 1);
    bool changed = false, averageChanged = false;
    const auto box = base.mean->evalActiveVoxelBoundingBox();
    for (auto it = box.begin(); it; ++it)
    {
        const float mu = base.mean->tree().getValue(*it), sigma = base.sigma->tree().getValue(*it);
        EXPECT_EQ(calibrated.mean->tree().getValue(*it), mu);
        EXPECT_EQ(calibrated.sigma->tree().getValue(*it), sigma);
        const float delta = std::abs(calibrated.calibrated->tree().getValue(*it) - mu);
        EXPECT_LT(delta, .4f * sigma + 1.e-6f);
        changed |= delta > 1.e-5f;

        // G starts from C and scales each 0.02 offset step by the fixed prior,
        // even where the oblique stripes change the fitted amplitude used by F.
        const float average = base.average->tree().getValue(*it);
        EXPECT_EQ(calibrated.average->tree().getValue(*it), average);
        const float adjusted = calibrated.averageCalibrated->tree().getValue(*it);
        const float shift = std::abs(adjusted - average);
        EXPECT_LT(shift, .4f * o.sigma + 1.e-6f);
        if (adjusted == std::nextafter(5.f * o.sigma, 0.f)) continue;
        const float steps = shift / (.02f * o.sigma);
        EXPECT_LT(std::abs(steps - std::round(steps)), 1.e-4f);
        averageChanged |= shift > 1.e-5f && sigma > o.sigma + 1.e-5f;
    }
    EXPECT_TRUE(changed);
    EXPECT_TRUE(averageChanged);
}

CPU_TEST(CloudGPISLODInvalidInput)
{
    auto o = cloudOptions();
    auto grid = cloudDensity(0);
    o.coarseResolution = 1;
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
    o.coarseResolution = o.fineResolution;
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
    o = cloudOptions();
    o.transmissionSamples = 3;
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
    o = cloudOptions();
    o.ell = 0.f;
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
    o = cloudOptions();
    o.sigma = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
    o = cloudOptions();
    o.extinctionScale = -1.f;
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
    o = cloudOptions();
    grid->tree().setValue(Coord(0), -.01f);
    EXPECT_THROW(CloudGPISLOD::fit(*grid, o));
}
} // namespace Falcor
