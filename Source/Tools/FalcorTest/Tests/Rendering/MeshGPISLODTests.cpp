#include "Testing/UnitTest.h"
#include "MeshGPISLOD.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace Falcor
{
GPU_TEST(MeshGPISDirectionalCubic)
{
    ctx.createProgram("Tests/Rendering/MeshDirectionalCubic.cs.slang", "main");
    auto device = ctx.getDevice();
    const float values[8] = {.8f, .3f, .2f, .9f, .4f, .7f, .5f, .1f};
    auto volume = device->createTexture3D(2, 2, 2, ResourceFormat::R32Float, 1, values, ResourceBindFlags::ShaderResource);
    float4 precision[16];
    for (int i = 0; i < 8; ++i)
    {
        precision[2*i] = float4(2.f + i, 3.f, 4.f, 0.f);
        precision[2*i + 1] = float4(.25f, -.5f, .75f, 0.f);
    }
    auto field = ctx["gField"];
    field["mountainCells"] = int3(1);
    field["mountainMean"] = volume;
    field["mountainSigma"] = volume;
    field["mountainEll"] = volume;
    field["mountainFitted"] = 1u;
    field["spatialEnabled"] = 1u;
    field["spatialEllBounds"] = float2(.01f, 10.f);
    field["spatialPrecision"] = device->createStructuredBuffer(2 * sizeof(float4), 8, ResourceBindFlags::ShaderResource,
                                                              MemoryType::DeviceLocal, precision);
    ctx.allocateStructuredBuffer("result", 8);
    ctx.runProgram(8, 1, 1);
    const auto data = ctx.readBuffer<float4>("result");
    // Direction proportional to (8, -6, 5), including all three signed cross terms.
    for (int i = 0; i < 8; ++i)
    {
        const double q = ((2. + i)*64 + 3.*36 + 4.*25 + 2.*(-.25*48 - .5*40 - .75*30)) / 125.;
        EXPECT_LT(std::abs(data[i].w - 1. / std::sqrt(q)), 2.e-6);
        for (int k = 0; k < 3; ++k) EXPECT_LT(data[i][k], 2.e-6f);
    }
}

CPU_TEST(MeshGPISLODProjectionAndPrior)
{
    openvdb::initialize();
    constexpr double h = 0.125;
    constexpr float sigma = 0.02f, ell = 0.25f;
    for (const auto [n, target] : {std::pair{8, 0}, std::pair{9, 0}, std::pair{17, 4}, std::pair{16, 2}})
    {
        const int m = target ? target : n / 2 + 1;
        auto field = openvdb::FloatGrid::create(2.f);
        auto transform = openvdb::math::Transform::createLinearTransform(h);
        transform->postTranslate(openvdb::Vec3d(-2., 1., .25));
        field->setTransform(transform);
        auto plane = [=](double x, double y, double z) { return h * (x - (n - 1) * .5 + .25 * y - .125 * z); };
        auto access = field->getAccessor();
        const openvdb::CoordBBox fineBox(openvdb::Coord(0), openvdb::Coord(n - 1));
        for (auto it = fineBox.begin(); it; ++it)
        {
            const auto& p = *it;
            access.setValue(p, float(plane(p.x(), p.y(), p.z())));
        }

        auto fit = MeshGPISLOD::fit(*field, sigma, ell, .5f, 3.f, target);
        const auto box = fit.mean->evalActiveVoxelBoundingBox();
        ASSERT_TRUE(box.min() == openvdb::Coord(0) && box.max() == openvdb::Coord(m - 1));
        EXPECT_LT((field->indexToWorld(fineBox.max()) - fit.mean->indexToWorld(box.max())).length(), 1.e-7);
        double meanError = 0., sigmaError = 0., ellError = 0.;
        for (auto it = box.begin(); it; ++it)
        {
            const auto p = field->worldToIndex(fit.mean->indexToWorld(*it));
            meanError = std::max(meanError, std::abs(plane(p.x(), p.y(), p.z()) - fit.mean->tree().getValue(*it)));
            sigmaError = std::max(sigmaError, double(std::abs(sigma - fit.sigma->tree().getValue(*it))));
            ellError = std::max(ellError, double(std::abs(ell - fit.ell->tree().getValue(*it))));
        }
        EXPECT_LT(meanError, 2.e-6);
        EXPECT_LT(sigmaError, 2.e-6);
        EXPECT_LT(ellError, 1.e-5);

        // A high-frequency ripple deliberately lies outside the coarse trilinear space.
        for (auto it = fineBox.begin(); it; ++it)
        {
            float delta = ((*it).x() + (*it).y()) % 2 ? .125f : -.125f;
            access.setValue(*it, access.getValue(*it) + delta);
        }
        fit = MeshGPISLOD::fit(*field, 0.f, ell, .5f, 3.f, target);
        // Check the normal equations A^T(A mu - f) = 0 independently at every coarse DOF.
        // In particular this catches decimation and an assumed 2:1 index ratio for even N.
        std::vector<double> normalResidual(m * m * m, 0.);
        for (auto it = fineBox.begin(); it; ++it)
        {
            const auto p = (*it).asVec3d() * (double(m - 1) / (n - 1));
            const openvdb::Coord low(std::min(int(p.x()), m - 2), std::min(int(p.y()), m - 2), std::min(int(p.z()), m - 2));
            const auto f = p - low.asVec3d();
            auto weight = [&](int i) { return (i & 1 ? f.x() : 1. - f.x()) * (i & 2 ? f.y() : 1. - f.y()) * (i & 4 ? f.z() : 1. - f.z()); };
            auto corner = [&](int i) { return low.offsetBy(i & 1, (i >> 1) & 1, i >> 2); };
            double diff = -access.getValue(*it);
            for (int i = 0; i < 8; ++i)
                diff += weight(i) * fit.mean->tree().getValue(corner(i));
            for (int i = 0; i < 8; ++i)
            {
                const auto c = corner(i);
                normalResidual[c.x() + m * (c.y() + m * c.z())] += weight(i) * diff;
            }
        }
        double maxResidual = 0.;
        for (double r : normalResidual)
            maxResidual = std::max(maxResidual, std::abs(r));
        EXPECT_LT(maxResidual, 2.e-5);
        const auto center = openvdb::Coord(m / 2);
        EXPECT_GT(fit.sigma->tree().getValue(center), .01f);
        EXPECT_GT(fit.ell->tree().getValue(center), 0.f);
    }
}

CPU_TEST(MeshGPISLODSubcellLayers)
{
    openvdb::initialize();
    constexpr int n = 49;
    constexpr double h = 2. / (n - 1);
    auto fine = openvdb::FloatGrid::create(2.f);
    auto transform = openvdb::math::Transform::createLinearTransform(h);
    transform->postTranslate(openvdb::Vec3d(-1.));
    fine->setTransform(transform);
    const openvdb::CoordBBox box(openvdb::Coord(0), openvdb::Coord(n - 1));
    auto write = fine->getAccessor();
    for (auto it = box.begin(); it; ++it)
    {
        double z = -1. + h * (*it).z();
        // Both thin slabs are inside the single target cell, away from all eight corner nodes.
        write.setValue(*it, float(std::abs(std::abs(z) - .35) - .045));
    }
    auto fit = MeshGPISLOD::fit(*fine, 0.f, .05f, .5f, 3.f, 2);
    EXPECT_EQ(fit.sigma->activeVoxelCount(), 8u);
    double avgSigma = 0.;
    for (auto it = fit.sigma->cbeginValueOn(); it; ++it)
    {
        avgSigma += *it / 8.;
        EXPECT_GT(fit.mean->tree().getValue(it.getCoord()), 0.f);
    }
    EXPECT_GT(avgSigma, .03);
    EXPECT_THROW(MeshGPISLOD::fit(*fine, 0.f, .05f, .5f, 3.f, 1));
    EXPECT_THROW(MeshGPISLOD::fit(*fine, 0.f, .05f, .5f, 3.f, n));
}
} // namespace Falcor
