#include "Testing/UnitTest.h"
#include "Core/Platform/OS.h"
#include "MeshDistanceField.h"
#include "MeshMaterialBake.h"
#include "MeshSpatialFit.h"
#include <cmath>
#include <fstream>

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

CPU_TEST(MeshSpatialFitSurfaceMoments)
{
    openvdb::initialize();
    using Coord = openvdb::Coord;
    using V3 = openvdb::Vec3d;

    // A closed slab with a diagonal V on top, y = |x + z| / 2.
    // The crease passes through a tile corner, and the OBJ has no UVs.
    struct File
    {
        std::filesystem::path path;
        ~File()
        {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    };
    const auto base = std::filesystem::temp_directory_path() / getTempFilePath().filename();
    const File file{base.string() + ".obj"};
    {
        std::ofstream obj(file.path);
        obj << "v -0.75 -0.5 -0.75\nv 0.75 -0.5 -0.75\nv 0.75 -0.5 0.75\nv -0.75 -0.5 0.75\n"
               "v -0.75 0.75 -0.75\nv 0.75 0 -0.75\nv 0.75 0.75 0.75\nv -0.75 0 0.75\n"
               "f 1 2 3 4\nf 5 8 6\nf 8 7 6\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n";
        ASSERT_TRUE(obj.good());
    }
    const MeshDistanceField mesh(file.path);
    ASSERT_TRUE(!mesh.hasTexCoords());

    constexpr int samples = 512;
    constexpr float h = .125f, fineH = 1.f / 256.f, fineEll = .03125f, fixedSigma = .032f;
    const Coord center(8), shortAxis(9, 8, 7);
    const openvdb::CoordBBox box(Coord(0), Coord(16));
    auto grid = [&]()
    {
        auto g = openvdb::FloatGrid::create();
        auto transform = openvdb::math::Transform::createLinearTransform(h);
        transform->postTranslate(V3(-1.));
        g->setTransform(transform);
        return g;
    };
    MeshGPISLOD::Result coarse{grid(), grid(), grid()};
    for (auto it = box.begin(); it; ++it)
        coarse.mean->tree().setValue(*it, (*it).y() * h - 1.f);
    coarse.sigma->fill(box, fixedSigma, true);
    coarse.sigma->tree().setValue(shortAxis, 1.e-5f); // Force the minimum length at another node on the crease.
    coarse.ell->fill(box, fineEll, true);

    const auto moments = MeshMaterial::collectSurfaceMoments(mesh, *coarse.mean, samples);
    double area = 0.;
    for (const auto& entry : moments)
        area += entry.second.weight;
    // Bottom, four trapezoids and two sloping triangles.
    EXPECT_LT(std::abs(area - (2.25 + 4. * 1.5 * .875 + 2.25 * std::sqrt(1.5))), 1.e-10);
    ASSERT_TRUE(moments.count(center) == 1);
    const auto& m = moments.at(center);
    ASSERT_GT(m.weight, 0.);
    // In units of h, integrate (1-|x|)(1-|z|)(1-|x+z|/2) over [-1,1]^2.
    // This gives mass 23/30 before the surface Jacobian and mean height 9/46.
    EXPECT_LT(std::abs(m.weight / (h * h) - std::sqrt(1.5) * 23. / 30.), .09);
    EXPECT_LT(std::abs(m.first.y() / m.weight - (std::sqrt(2. / 3.) - 1.)), 1.e-6);
    const double mean = m.valueFirst / m.weight;
    const double variance = m.valueSecond / m.weight - mean * mean;
    EXPECT_LT(std::abs(mean / h + 9. / 46.), .03);
    ASSERT_GT(variance, 0.);
    EXPECT_LT(std::abs(variance / (h * h) - 165. / 7406.), .005);
    // Along u=(1,0,1)/sqrt(2), d = n - grad(mu) projects to +/-1/sqrt(3).
    const double uMean = (m.first.x() + m.first.z()) / (std::sqrt(2.) * m.weight);
    const double uVariance = .5 * (m.second(0, 0) + m.second(2, 2) + 2. * m.second(0, 2)) / m.weight - uMean * uMean;
    EXPECT_LT(std::abs(uVariance - 1. / 3.), .01);

    for (bool refit : {false, true})
    {
        const auto fit = MeshSpatial::fitMoments(mesh, coarse, fineH, 0.f, fineEll, samples, refit);
        const double sigma = coarse.sigma->tree().getValue(center);
        EXPECT_LT(std::abs(sigma - (refit ? std::sqrt(variance) : fixedSigma)), 1.e-7);
        const V3 diag(fit.precisionDiag->tree().getValue(center));
        const V3 off(fit.precisionOff->tree().getValue(center));
        const double q = .5 * (diag.x() + diag.z()) + off.y();
        EXPECT_GT(off.y(), 0.);
        EXPECT_LT(std::abs(sigma * sigma * q - uVariance), 1.e-6);
        // The two null directions are capped at the longest admissible length.
        EXPECT_LT(std::abs(.5 * (diag.x() + diag.z()) - off.y() - 1. / (h * h)), 1.e-3);
        EXPECT_LT(std::abs(diag.y() - 1. / (h * h)), 1.e-3);
        EXPECT_GE(fit.minEll, .5f * fineH);
        EXPECT_LE(fit.minEll, 1. / std::sqrt(q) + 1.e-6);
        EXPECT_LT(std::abs(fit.maxEll - h), 1.e-6);
        if (!refit) EXPECT_LT(std::abs(fit.minEll - .5f * fineH), 1.e-7);
    }
}
} // namespace Falcor
