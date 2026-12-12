#include "Testing/UnitTest.h"
#include "Core/Platform/OS.h"
#include "MeshDistanceField.h"
#include "MeshMaterialBake.h"
#include "MeshSDFBake.h"
#include <array>
#include <cmath>
#include <fstream>

namespace Falcor
{
namespace
{
using V3 = openvdb::Vec3d;
const V3 corners[] =
    {{-.5, -.5, -.5}, {.5, -.5, -.5}, {.5, -.5, .5}, {-.5, -.5, .5}, {-.5, .5, -.5}, {.5, .5, -.5}, {.5, .5, .5}, {-.5, .5, .5}};
const int faces[][4] = {{0, 1, 2, 3}, {4, 7, 6, 5}, {0, 4, 5, 1}, {1, 5, 6, 2}, {2, 6, 7, 3}, {3, 7, 4, 0}};
const V3 normals[] = {{0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {1, 0, 0}, {0, 0, 1}, {-1, 0, 0}};

V3 albedo(double x, V3 n)
{
    V3 u(.25 - 1.2 * x, -.3 + .6 * n.x() - 1.1 * n.y() + .35 * n.z(), .4 + .7 * n.x() + .8 * n.z());
    for (int i = 0; i < 3; ++i)
        u[i] = 1. / (1. + std::exp(-u[i]));
    return u;
}

// A separate strip on the atlas for each face preserves the discontinuous normal feature.
struct CubeAtlas
{
    std::filesystem::path obj, texture, output;
    CubeAtlas()
    {
        const auto base = std::filesystem::temp_directory_path() / getTempFilePath().filename();
        obj = base.string() + ".obj";
        texture = base.string() + ".tga";
        output = base.string() + ".vdb";
        std::ofstream mesh(obj);
        constexpr int strip = 64, width = 6 * strip;
        mesh.precision(12);
        for (auto p : corners)
            mesh << "v " << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
        for (int i = 0; i < 6; ++i)
            for (int v : faces[i])
                mesh << "vt " << (i * strip + .5 + (strip - 1) * (corners[v].x() + .5)) / width << " 0.5\n";
        for (int i = 0; i < 6; ++i)
        {
            mesh << 'f';
            for (int j = 0; j < 4; ++j)
                mesh << ' ' << faces[i][j] + 1 << '/' << 4 * i + j + 1;
            mesh << '\n';
        }
        std::ofstream image(texture, std::ios::binary);
        std::array<uint8_t, 18> header{};
        header[2] = 2; // Uncompressed TGA, 24-bit BGR.
        header[12] = width & 255;
        header[13] = width >> 8;
        header[14] = 2;
        header[16] = 24;
        header[17] = 32;
        image.write(reinterpret_cast<const char*>(header.data()), header.size());
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < width; ++x)
            {
                V3 a = albedo(double(x % strip) / (strip - 1) - .5, normals[x / strip]);
                for (int j : {2, 1, 0})
                {
                    double s = a[j] <= .0031308 ? 12.92 * a[j] : 1.055 * std::pow(a[j], 1. / 2.4) - .055;
                    image.put(static_cast<char>(std::lround(255. * s)));
                }
            }
    }
    ~CubeAtlas()
    {
        std::error_code ignore;
        std::filesystem::remove(obj, ignore);
        std::filesystem::remove(texture, ignore);
        std::filesystem::remove(output, ignore);
    }
};

openvdb::Vec3SGrid::Ptr channel(const openvdb::GridPtrVec& grids, const char* name)
{
    for (auto& grid : grids)
        if (grid->getName() == name)
            return openvdb::gridPtrCast<openvdb::Vec3SGrid>(grid);
    return nullptr;
}
} // namespace

CPU_TEST(MeshMaterialBakeRecoverFieldAndGradient)
{
    openvdb::initialize();
    const CubeAtlas files;
    const MeshDistanceField mesh(files.obj, true);
    // A prescribed coarse mean mu=x isolates the known value and gradient coefficients.
    auto sdf = openvdb::FloatGrid::create();
    auto transform = openvdb::math::Transform::createLinearTransform(.25);
    transform->postTranslate(V3(-1.));
    sdf->setTransform(transform);
    for (int z = 0; z < 9; ++z)
        for (int y = 0; y < 9; ++y)
            for (int x = 0; x < 9; ++x)
                sdf->tree().setValue(openvdb::Coord(x, y, z), .25f * x - 1.f);

    auto grids = MeshMaterial::bake(mesh, *sdf, 1, 4096, files.texture);
    const char* names[] = {"mat_u0", "mat_c", "mat_bx", "mat_by", "mat_bz"};
    const V3 expected[] = {{.25, .3, 1.1}, {1.2, 0, 0}, {0, .6, .7}, {0, -1.1, 0}, {0, .35, .8}};
    for (int i = 0; i < 5; ++i)
    {
        auto grid = channel(grids, names[i]);
        ASSERT_TRUE(bool(grid));
        V3 value(grid->tree().getValue(openvdb::Coord(0)));
        for (int k = 0; k < 3; ++k)
            EXPECT_LT(std::abs(value[k] - expected[i][k]), .03) << names[i] << " channel " << k;
    }

    // Midpoint quadrature on each original quad is independent of the clipper and sampler.
    // Cube faces lie exactly on internal material grid planes (unique half-open ownership).
    grids = MeshMaterial::bake(mesh, *sdf, 4, 512, files.texture);
    auto mean = channel(grids, "mat_albedo");
    ASSERT_TRUE(bool(mean));
    EXPECT_LT(std::abs(mean->metaValue<double>("material_surface_area") - 6.), 1.e-10);
    constexpr int q = 32;
    std::array<int, 64> counts{};
    std::array<V3, 64> sums;
    sums.fill(V3(0.));
    for (int face = 0; face < 6; ++face)
        for (int i = 0; i < q; ++i)
            for (int j = 0; j < q; ++j)
            {
                const double u = (i + .5) / q, v = (j + .5) / q;
                const auto& f = faces[face];
                V3 p = corners[f[0]] + (corners[f[1]] - corners[f[0]]) * u + (corners[f[3]] - corners[f[0]]) * v;
                const int index = int((p.x() + 1) * 2) + 4 * int((p.y() + 1) * 2) + 16 * int((p.z() + 1) * 2);
                ++counts[index];
                sums[index] += albedo(p.x(), normals[face]);
            }
    for (int i = 0; i < 64; ++i)
    {
        openvdb::Coord cell(i % 4, (i / 4) % 4, i / 16);
        EXPECT_EQ(mean->tree().isValueOn(cell), counts[i] > 0);
        if (counts[i])
        {
            V3 value(mean->tree().getValue(cell));
            for (int k = 0; k < 3; ++k)
                EXPECT_LT(std::abs(value[k] - sums[i][k] / counts[i]), .012) << "cell " << i << " channel " << k;
        }
    }
}

CPU_TEST(MeshMaterialBakeRefitsEachLOD)
{
    const CubeAtlas files;
    const MeshDistanceField mesh(files.obj, true);
    MeshSDF::BakeOptions options;
    auto& mat = options.material.emplace();
    mat.resolution = 3;
    mat.samplesPerCell = 256;
    mat.albedo = files.texture;
    mat.layerAxis = "z";
    options.lod.emplace();
    MeshSDF::bake(files.obj, files.output, 16, .125, options);
    auto coarse = GPISDensity::readFloatGrid(files.output, "mean_L1");
    auto fine = GPISDensity::readFloatGrid(files.output, "sdf");
    EXPECT_EQ(fine->metaValue<int32_t>("gpis.lodVersion"), 1);
    EXPECT_EQ(fine->metaValue<float>("gpis.fineSigma"), 0.f);
    EXPECT_EQ(fine->metaValue<float>("gpis.fineEll"), float(2.*fine->voxelSize().x()));
    // Hold M, texture, samples and seed fixed so only the training geometry differs.
    const auto control = MeshMaterial::bake(mesh, *coarse, 2, mat.samplesPerCell, mat.albedo, 2);
    const auto wrongLevel = MeshMaterial::bake(mesh, *fine, 2, mat.samplesPerCell, mat.albedo, 2);
    openvdb::io::File file(files.output.string());
    file.open();
    auto read = [&](const std::string& name) { return openvdb::gridPtrCast<openvdb::Vec3SGrid>(file.readGrid(name)); };
    EXPECT_EQ(read("mat_albedo")->metaValue<int32_t>("material_resolution"), 3);
    EXPECT_EQ(read("mat_albedo_L1")->metaValue<int32_t>("material_resolution"), 2);
    double levelDifference = 0.;
    for (auto& g : control)
    {
        const auto name = g->getName();
        const auto expected = channel(control, name.c_str());
        const auto baked = read(name + "_L1");
        const auto wrong = channel(wrongLevel, name.c_str());
        ASSERT_TRUE(baked && baked->tree().hasSameTopology(expected->tree()));
        for (auto it = expected->cbeginValueOn(); it; ++it)
        {
            const auto cell = it.getCoord();
            EXPECT_LT((baked->tree().getValue(cell) - *it).length(), 1.e-5f);
            levelDifference = std::max(levelDifference, double((wrong->tree().getValue(cell) - *it).length()));
        }
    }
    EXPECT_GT(levelDifference, .01);
    file.close();

    // A direct reduction can choose the material grid independently of the geometry.
    options.lod->coarseResolution = 4;
    options.lod->coarseMaterialResolution = 5;
    MeshSDF::bake(files.obj, files.output, 16, .125, options);
    file.open();
    EXPECT_EQ(file.readGrid("mean_L1")->evalActiveVoxelBoundingBox().dim().x(), 4);
    EXPECT_EQ(read("mat_albedo")->metaValue<int32_t>("material_resolution"), 3);
    EXPECT_EQ(read("mat_albedo_L1")->metaValue<int32_t>("material_resolution"), 5);
}
} // namespace Falcor
