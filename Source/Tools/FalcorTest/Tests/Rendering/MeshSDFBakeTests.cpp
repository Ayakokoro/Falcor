#include "Testing/UnitTest.h"
#include "Core/Platform/OS.h"
#include "DensityGridUtils.h"
#include "MeshACFPairs.h"
#include "MeshSDFBake.h"
#include "MeshSpatialFit.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>

namespace Falcor
{
CPU_TEST(MeshSDFBakeResolutionAndDistance)
{
    struct Files
    {
        std::filesystem::path mesh, output;
        ~Files()
        {
            std::error_code ignored;
            std::filesystem::remove(mesh, ignored);
            std::filesystem::remove(output, ignored);
        }
    };
    const auto base = std::filesystem::temp_directory_path() / getTempFilePath().filename();
    Files files{base.string() + ".obj", base.string() + ".vdb"};
    {
        std::ofstream obj(files.mesh);
        obj << "v 2 -2 5\nv 6 -2 5\nv 6 -2 7\nv 2 -2 7\n"
               "v 2 0 5\nv 6 0 5\nv 6 0 7\nv 2 0 7\n"
               "f 1 2 3 4\nf 5 8 7 6\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n";
        ASSERT_TRUE(obj.good());
    }

    // Include a partial final VDB leaf, a power of two, and exact surface zeros.
    for (int n : {21, 32})
    {
        const float h = MeshSDF::bake(files.mesh, files.output, n, 0.125);
        auto grid = GPISDensity::readFloatGrid(files.output, "sdf");
        const auto box = grid->evalActiveVoxelBoundingBox();
        ASSERT_TRUE(box.min() == openvdb::Coord(0) && box.max() == openvdb::Coord(n - 1));
        EXPECT_EQ(grid->activeVoxelCount(), uint64_t(n) * n * n);
        EXPECT_TRUE(grid->getGridClass() == openvdb::GRID_LEVEL_SET);
        const openvdb::Vec3d origin(1.5, -3.5, 3.5);
        EXPECT_LT((grid->indexToWorld(openvdb::Coord(0)) - origin).length(), 1.e-6);
        EXPECT_LT((grid->voxelSize() - openvdb::Vec3d(5. / (n - 1))).length(), 1.e-6);
        EXPECT_LT(std::abs(h - 5. / (n - 1)), 1.e-6);
        auto accessor = grid->getConstAccessor();
        double maxError = 0.;
        for (auto it = box.begin(); it; ++it)
        {
            const auto p = grid->indexToWorld(*it);
            const double x = std::abs(p.x() - 4.) - 2., y = std::abs(p.y() + 1.) - 1., z = std::abs(p.z() - 6.) - 1.;
            const double truth = std::hypot(std::max(0., x), std::max(0., y), std::max(0., z)) + std::min(0., std::max({x, y, z}));
            maxError = std::max(maxError, std::abs(accessor.getValue(*it) - truth));
        }
        EXPECT_LT(maxError, 2.e-5);
    }
    EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 1));
    EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 16, -1.));
    EXPECT_THROW(MeshSDF::bake(files.mesh, files.mesh, 16));
    EXPECT_EQ(GPISDensity::readFloatGrid(files.output, "sdf")->activeVoxelCount(), uint64_t(32) * 32 * 32);

    MeshSDF::BakeOptions options;
    auto& lod = options.lod.emplace();
    lod.momentFit = "invalid";
    EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 21, .125, options));
    lod.momentFit = "surface";
    MeshSDF::bake(files.mesh, files.output, 21, .125, options);
    const auto fine = GPISDensity::readFloatGrid(files.output, "sdf");
    const auto coarse = GPISDensity::readFloatGrid(files.output, "mean_L1");
    EXPECT_EQ(coarse->metaValue<std::string>("gpis.momentFit"), "surface");
    EXPECT_GT(coarse->metaValue<int64_t>("gpis.momentNodes"), 0);
    EXPECT_GT(fine->metaValue<float>("gpis.minEll"), 0.f);
    EXPECT_EQ(fine->metaValue<float>("gpis.latticeSpacing"), .5f * fine->metaValue<float>("gpis.minEll"));
    EXPECT_TRUE(!(*coarse)["gpis.acfVersion"]);

    lod.acfRangeCells = 6;
    EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 21, .125, options));
    lod.multiscaleACF = true;
    for (int invalidRange : {-1, 1, 65})
    {
        lod.acfRangeCells = invalidRange;
        EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 21, .125, options));
    }
    lod.acfRangeCells = 0;
    EXPECT_EQ(lod.acfSplitLimit, .99f);
    for (float invalidLimit : {-.01f, .991f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
    {
        lod.acfSplitLimit = invalidLimit;
        EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 21, .125, options));
    }
    lod.acfSplitLimit = .99f;
    lod.momentFit = "none";
    EXPECT_THROW(MeshSDF::bake(files.mesh, files.output, 21, .125, options));
    lod.momentFit = "surface";
    MeshSDF::bake(files.mesh, files.output, 21, .125, options);
    const auto mean = GPISDensity::readFloatGrid(files.output, "mean_L1");
    const auto beta = GPISDensity::readFloatGrid(files.output, "acf_split_L1");
    EXPECT_EQ(mean->metaValue<int32_t>("gpis.acfVersion"), 1);
    const auto stats = MeshSDF::readAcfStats(files.output);
    EXPECT_EQ(mean->metaValue<float>("gpis.acfSplitLimit"), .99f);
    EXPECT_EQ(stats.at("SplitLimit"), double(.99f));
    EXPECT_EQ(stats.at("ValidationPairs"), double(mean->metaValue<int64_t>("gpis.acfValidationPairs")));
    EXPECT_LE(mean->metaValue<float>("gpis.acfMultiRMSE"), mean->metaValue<float>("gpis.acfSingleRMSE"));
    EXPECT_TRUE(beta->transform() == mean->transform());
    const auto domain = mean->evalActiveVoxelBoundingBox();
    EXPECT_TRUE(beta->evalActiveVoxelBoundingBox() == domain);
    EXPECT_EQ(beta->activeVoxelCount(), domain.volume());
    int64_t splitNodes = 0, extendedNodes = 0;
    float maximum = 0.f;
    for (auto it = domain.begin(); it; ++it)
    {
        const float b = beta->tree().getValue(*it);
        EXPECT_TRUE(b >= 0.f && b <= lod.acfSplitLimit);
        splitNodes += b > 0.f;
        extendedNodes += b > .84f;
        maximum = std::max(maximum, b);
        EXPECT_EQ(mean->tree().getValue(*it), coarse->tree().getValue(*it));
    }
    EXPECT_EQ(mean->metaValue<int64_t>("gpis.acfSplitNodes"), splitNodes);
    EXPECT_EQ(mean->metaValue<int64_t>("gpis.acfExtendedNodes"), extendedNodes);
    EXPECT_EQ(stats.at("ExtendedNodes"), double(extendedNodes));
    EXPECT_LE(splitNodes, mean->metaValue<int64_t>("gpis.acfNodes"));
    EXPECT_EQ(mean->metaValue<float>("gpis.acfMaxSplit"), maximum);
    const auto source = GPISDensity::readFloatGrid(files.output, "sdf");
    // The same unsplit principal lengths must bound both lobes after interpolation.
    const float shortBound = fine->metaValue<float>("gpis.minEll") / std::sqrt(1.f + 2.5f * maximum);
    const float longBound = fine->metaValue<float>("gpis.maxEll") / std::sqrt(1.f - maximum);
    EXPECT_GT(source->metaValue<float>("gpis.minEll"), 0.f);
    EXPECT_LE(source->metaValue<float>("gpis.minEll"), shortBound * 1.000001f);
    EXPECT_GE(source->metaValue<float>("gpis.maxEll"), longBound * .999999f);
    EXPECT_TRUE(std::isfinite(source->metaValue<float>("gpis.maxEll")));
    EXPECT_EQ(source->metaValue<float>("gpis.latticeSpacing"), .5f * source->metaValue<float>("gpis.minEll"));

    lod.acfRangeCells = 6;
    lod.acfSplitLimit = .84f;
    MeshSDF::bake(files.mesh, files.output, 21, .125, options);
    const auto longStats = MeshSDF::readAcfStats(files.output);
    EXPECT_EQ(longStats.at("RangeCells"), 6.);
    EXPECT_EQ(longStats.at("SplitLimit"), double(.84f));
    EXPECT_LE(longStats.at("MaxSplit"), double(.84f));
    EXPECT_EQ(longStats.at("ExtendedNodes"), 0.);
    EXPECT_LE(longStats.at("SurfaceMaxDistance"), 6. * mean->voxelSize().x() + 1.e-6);
}

CPU_TEST(MeshSDFBakeMultiscaleACF)
{
    openvdb::initialize();
    // Fix a one-fine-cell baseline length and the coarse mean. This isolates
    // the ACF fit from both the mean projection and the gradient regression.
    constexpr float h = .0625f;
    auto fine = openvdb::FloatGrid::create(1.f);
    fine->setTransform(openvdb::math::Transform::createLinearTransform(h));
    const openvdb::CoordBBox box(openvdb::Coord(0), openvdb::Coord(32));
    fine->fill(box, 0.f, true);
    const auto coarse = MeshGPISLOD::fit(*fine, h, h, .5f, 3.f, 5);
    const auto spatial = MeshSpatial::fit(*fine, coarse, h, h);

    // A homogeneous prior with no residual should keep a single scale.
    const auto flat = MeshSpatial::fitMultiscale(*fine, coarse, spatial, h, h);
    EXPECT_EQ(flat->activeVoxelCount(), 125u);
    for (auto it = flat->cbeginValueOn(); it; ++it) EXPECT_EQ(*it, 0.f);
    EXPECT_TRUE(MeshSpatial::collectAcfPairs(*fine, *coarse.mean, 0.f, h, 4).empty());

    // With no prior, translating this residual along x or y has correlation
    // one wherever the window contains nonzero variance.
    auto access = fine->getAccessor();
    for (auto it = box.begin(); it; ++it)
        access.setValue(*it, h * std::sin(.2f * ((*it).z() - 16)));
    const auto split = MeshSpatial::fitMultiscale(*fine, coarse, spatial, 0.f, h);
    EXPECT_LT(coarse.mean->metaValue<float>("gpis.acfMultiRMSE"), coarse.mean->metaValue<float>("gpis.acfSingleRMSE"));
    EXPECT_GT(coarse.mean->metaValue<int64_t>("gpis.acfValidationPairs"), 0);
    EXPECT_LT(coarse.mean->metaValue<float>("gpis.acfValidationMultiRMSE"), coarse.mean->metaValue<float>("gpis.acfValidationSingleRMSE"));
    const openvdb::Coord center(2);
    const double b = split->tree().getValue(center);
    EXPECT_EQ(b, double(.99f));
    EXPECT_GT(coarse.mean->metaValue<int64_t>("gpis.acfExtendedNodes"), 0);
    const double atTwoCells = (2. * std::exp(-2. * (1. + 2.5 * b)) + 5. * std::exp(-2. * (1. - b))) / 7.;
    EXPECT_GT(atTwoCells, std::exp(-2.));
    EXPECT_EQ(coarse.sigma->tree().getValue(center), h);
    EXPECT_EQ(spatial.precisionDiag->tree().getValue(center).x(), 1.f / (h * h));

    // The optimum here saturates the upper bound. Check both legacy and
    // off-grid caps, including a limit below the first ordinary candidate.
    for (float limit : {0.f, .013f, .84f, .913f})
    {
        const auto capped = MeshSpatial::fitMultiscale(*fine, coarse, spatial, 0.f, h, 0, limit);
        EXPECT_EQ(capped->tree().getValue(center), limit);
        EXPECT_EQ(coarse.mean->metaValue<float>("gpis.acfMaxSplit"), limit);
        EXPECT_EQ(coarse.mean->metaValue<float>("gpis.acfSplitLimit"), limit);
    }
}

CPU_TEST(MeshSDFBakeLongRangeACF)
{
    openvdb::initialize();
    using Coord = openvdb::Coord;
    constexpr float h = .125f;
    constexpr int ratio = 8;
    const openvdb::CoordBBox nodes(Coord(0), Coord(8));
    auto grid = [](double spacing)
    {
        auto g = openvdb::FloatGrid::create(1.f);
        g->setTransform(openvdb::math::Transform::createLinearTransform(spacing));
        return g;
    };
    auto fine = grid(h / ratio);
    MeshGPISLOD::Result coarse{grid(h), grid(h), grid(h)};
    coarse.sigma->fill(nodes, .01f, true);
    coarse.ell->fill(nodes, h, true);

    // Two corrugated slabs extruded along Y. Corresponding faces are 4.25
    // coarse cells apart, so rounding both endpoints loses their separation.
    auto depth = [](double z) { return std::min(std::abs(z - 2.), std::abs(z - 6.25)); };
    for (auto it = nodes.begin(); it; ++it)
        coarse.mean->tree().setValue(*it, float(h * (depth((*it).z()) - .625)));
    const openvdb::CoordBBox samples(Coord(0), Coord(8 * ratio));
    auto write = fine->getAccessor();
    for (auto it = samples.begin(); it; ++it)
    {
        // Fold X into half a period. In this domain the nearest point lies
        // on the segment z = .5625 + x / 4, with 0 <= x <= .5.
        const double x = std::abs(std::remainder(double((*it).x()) / ratio, 1.));
        const double z = depth(double((*it).z()) / ratio) - .5625;
        const double u = std::clamp((x + .25 * z) / 1.0625, 0., .5);
        const double d = std::copysign(std::hypot(x - u, z - .25 * u), z - .25 * x);
        write.setValue(*it, float(h * d));
    }

    const auto shortPairs = MeshSpatial::collectAcfPairs(*fine, *coarse.mean, 0.f, h, 2);
    EXPECT_TRUE(std::none_of(shortPairs.begin(), shortPairs.end(), [](const auto& p) { return p.surface && p.axis == 2; }));
    const auto pairs = MeshSpatial::collectAcfPairs(*fine, *coarse.mean, 0.f, h, 6);
    bool matched = false, voxel = false;
    for (const auto& p : pairs)
    {
        EXPECT_TRUE(p.distance > h && p.distance <= 6. * h + 1.e-6);
        EXPECT_TRUE(p.count > 0 && std::abs(p.target) <= 1. + 1.e-6);
        if (!p.surface) voxel = true;
        if (p.surface && p.axis == 2 && std::abs(p.distance - 4.25 * h) < 1.e-6 && p.validationCount > 0)
        {
            EXPECT_GT(p.target, .999);
            EXPECT_GT(p.validationTarget, .999);
            matched = true;
        }
    }
    EXPECT_TRUE(voxel && matched);

    // Fix the same isotropic precision for the local and extended fits.
    const auto spatial = MeshSpatial::fit(*fine, coarse, .01f, h);
    const auto local = MeshSpatial::fitMultiscale(*fine, coarse, spatial, 0.f, h);
    const auto extended = MeshSpatial::fitMultiscale(*fine, coarse, spatial, 0.f, h, 6);
    EXPECT_GT(coarse.mean->metaValue<int64_t>("gpis.acfVoxelPairs"), 0);
    EXPECT_GT(coarse.mean->metaValue<int64_t>("gpis.acfSurfacePairs"), 0);
    EXPECT_GE(coarse.mean->metaValue<float>("gpis.acfSurfaceMaxDistance"), 4.25f * h - 1.e-6f);
    int64_t changed = 0, aboveLegacy = 0;
    for (auto it = nodes.begin(); it; ++it)
    {
        const float b = extended->tree().getValue(*it);
        EXPECT_TRUE(b >= 0.f && b <= .99f);
        aboveLegacy += b > .84f;
        changed += b != local->tree().getValue(*it);
    }
    EXPECT_GT(changed, 0);
    EXPECT_EQ(changed, coarse.mean->metaValue<int64_t>("gpis.acfChangedNodes"));
    EXPECT_GT(aboveLegacy, 0);
    EXPECT_EQ(aboveLegacy, coarse.mean->metaValue<int64_t>("gpis.acfExtendedNodes"));
}
}
