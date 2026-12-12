#include "Testing/UnitTest.h"
#include "Core/Platform/OS.h"
#include "DensityGridUtils.h"
#include "MeshSDFBake.h"
#include <algorithm>
#include <cmath>
#include <fstream>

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
}
}
