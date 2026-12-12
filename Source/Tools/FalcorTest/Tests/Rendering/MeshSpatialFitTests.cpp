#include "Testing/UnitTest.h"
#include "MeshSpatialFit.h"
#include <cmath>

namespace Falcor
{
CPU_TEST(MeshSpatialFitDirectionalPrecision)
{
    openvdb::initialize();
    using V3 = openvdb::Vec3d;
    using Coord = openvdb::Coord;
    constexpr int n = 49;
    constexpr double h = 1. / (n - 1);
    constexpr float priorSigma = .003f, priorEll = .05f;
    auto fine = openvdb::FloatGrid::create(2.f);
    fine->setTransform(openvdb::math::Transform::createLinearTransform(h));
    const openvdb::CoordBBox box(Coord(0), Coord(n - 1));
    auto write = fine->getAccessor();
    double positiveXY = 0.;
    for (int tilt : {0, 1, -1, 2})
    {
        const V3 normal = tilt == 2 ? V3(1., 1., -1.) / std::sqrt(3.) : V3(1., tilt, 0.) / std::sqrt(2.);
        for (auto it = box.begin(); it; ++it)
        {
            const V3 p = (*it).asVec3d() * h - V3(.5);
            const double value = tilt == 0 ? p.z() : std::abs(std::abs(p.dot(normal)) - .18) - .045;
            write.setValue(*it, float(value));
        }
        const auto coarse = MeshGPISLOD::fit(*fine, priorSigma, priorEll, .5f, 3.f, 2);
        const auto shape = MeshSpatial::fit(*fine, coarse, priorSigma, priorEll);
        EXPECT_EQ(shape.precisionDiag->activeVoxelCount(), 8u);
        EXPECT_EQ(shape.precisionOff->activeVoxelCount(), 8u);
        EXPECT_TRUE(shape.precisionDiag->transform() == coarse.mean->transform());
        for (auto it = coarse.ell->cbeginValueOn(); it; ++it)
        {
            const auto p = it.getCoord();
            const auto d = V3(shape.precisionDiag->tree().getValue(p)) * double(*it) * double(*it);
            const auto c = V3(shape.precisionOff->tree().getValue(p)) * double(*it) * double(*it);
            if (!tilt)
            {
                EXPECT_LT((d - V3(1.)).length(), 1.e-5);
                EXPECT_LT(c.length(), 1.e-5);
                continue;
            }
            if (tilt == 2)
            {
                EXPECT_GT(c.x(), .1);
                EXPECT_LT(std::abs(c.x() + c.y()) + std::abs(c.x() + c.z()), 1.e-4);
                continue;
            }
            // Reflections change the xy term's sign. An axis-only or isotropic estimate cannot do this.
            EXPECT_GT(tilt * c.x(), .1);
            if (tilt == 1) positiveXY = c.x();
            else EXPECT_LT(std::abs(positiveXY + c.x()), 1.e-4);
            EXPECT_LT(std::abs(c.y()) + std::abs(c.z()), 1.e-5);
            EXPECT_LT(std::abs(d.x() - d.y()), 1.e-4);
            EXPECT_GT(d.x() - std::abs(c.x()), .24999);
            EXPECT_LT(d.x() + std::abs(c.x()), 4.0001);
            EXPECT_LT(std::abs((d.x() * d.y() - c.x() * c.x()) * d.z() - 1.), 1.e-4);
        }
    }
}
} // namespace Falcor
