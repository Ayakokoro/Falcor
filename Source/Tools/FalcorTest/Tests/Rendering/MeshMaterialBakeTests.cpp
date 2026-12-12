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

// A 60-degree rotation about (1,1,1) makes every atlas gradient oblique to the grid.
V3 rotated(V3 p)
{
    return V3(2. * p.x() - p.y() + 2. * p.z(), 2. * p.x() + 2. * p.y() - p.z(), -p.x() + 2. * p.y() + 2. * p.z()) / 3.;
}

// A separate strip on the atlas for each face preserves the discontinuous normal feature.
struct CubeAtlas
{
    using FaceColors = std::array<std::array<uint8_t, 3>, 6>;
    std::filesystem::path obj, texture, output;
    explicit CubeAtlas(bool rotate = false, double thickness = 1., const FaceColors* colors = nullptr)
    {
        const auto base = std::filesystem::temp_directory_path() / getTempFilePath().filename();
        obj = base.string() + ".obj";
        texture = base.string() + ".tga";
        output = base.string() + ".vdb";
        std::ofstream mesh(obj);
        constexpr int strip = 64, width = 6 * strip;
        mesh.precision(12);
        for (auto p : corners)
        {
            p.y() *= thickness;
            if (rotate) p = rotated(p);
            mesh << "v " << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
        }
        for (int i = 0; i < 6; ++i)
            for (int v : faces[i])
                mesh << "vt " << (i * strip + .5 + (strip - 1) * (colors ? .5 : corners[v].x() + .5)) / width << " 0.5\n";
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
                if (colors)
                {
                    for (int j : {2, 1, 0}) image.put(static_cast<char>((*colors)[x / strip][j]));
                    continue;
                }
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

// A single geometry feature vector per face, [0, n.x, n.y, n.z].
openvdb::FloatGrid::Ptr zeroMean()
{
    auto sdf = openvdb::FloatGrid::create();
    auto transform = openvdb::math::Transform::createLinearTransform(.25);
    transform->postTranslate(V3(-1.));
    sdf->setTransform(transform);
    sdf->fill(openvdb::CoordBBox(openvdb::Coord(0), openvdb::Coord(8)), 0.f, true);
    return sdf;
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

CPU_TEST(MeshMaterialBakeXYZOblique)
{
    openvdb::initialize();
    const CubeAtlas files(true);
    const MeshDistanceField mesh(files.obj, true);
    auto sdf = openvdb::FloatGrid::create();
    auto transform = openvdb::math::Transform::createLinearTransform(.25);
    transform->postTranslate(V3(-1.));
    sdf->setTransform(transform);
    const V3 axis = rotated(V3(1., 0., 0.));
    const openvdb::CoordBBox box(openvdb::Coord(0), openvdb::Coord(8));
    for (auto it = box.begin(); it; ++it)
        sdf->tree().setValue(*it, float(axis.dot(sdf->indexToWorld(*it))));

    // Here -mu is exactly collinear with the three position columns. The regularized
    // fit should recover the red spatial slope without creating a spurious G coefficient.
    auto grids = MeshMaterial::bake(mesh, *sdf, 1, 8192, files.texture, 3);
    EXPECT_EQ(channel(grids, "mat_albedo")->metaValue<int32_t>("material_version"), 2);
    auto read = [&](const char* name) { return V3(channel(grids, name)->tree().getValue(openvdb::Coord(0))); };
    const char* position[] = {"mat_px", "mat_py", "mat_pz"};
    const char* gradient[] = {"mat_bx", "mat_by", "mat_bz"};
    const V3 green = rotated(V3(.6, -1.1, .35)), blue = rotated(V3(.7, 0., .8));
    EXPECT_LT(std::abs(read("mat_c").x()), .01);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_LT(std::abs(read(position[i]).x() + 2.4 * axis[i]), .03);
        EXPECT_LT(std::abs(read(gradient[i]).y() - green[i]), .03);
        EXPECT_LT(std::abs(read(gradient[i]).z() - blue[i]), .03);
    }
}

CPU_TEST(MeshMaterialBakePositionCovariance)
{
    openvdb::initialize();
    const V3 tangent = rotated(V3(1., 0., 0.)), normal = rotated(V3(0., 1., 0.));
    constexpr int resolution = 5;
    constexpr double width = 2. / resolution;
    // Offset the slab from the cell center to distinguish covariance from raw second moments.
    // The mean is linear along the tangent. A uniform increase of the position
    // ridge would shift part of the red slope onto the collinear G feature.
    auto sdf = openvdb::FloatGrid::create();
    auto transform = openvdb::math::Transform::createLinearTransform(1.);
    transform->postTranslate(V3(-1.) - normal * (.11 * width));
    sdf->setTransform(transform);
    const openvdb::CoordBBox box(openvdb::Coord(0), openvdb::Coord(2));
    for (auto it = box.begin(); it; ++it)
        sdf->tree().setValue(*it, float(tangent.dot(sdf->indexToWorld(*it))));

    for (double halfGap : {.002, .03, .16})
    {
        // Only the two parallel faces intersect the center cell. Red varies along
        // the surface and green changes by 2.2 logits between the two faces.
        const CubeAtlas files(true, 2. * halfGap * width);
        const MeshDistanceField mesh(files.obj, true);
        const auto grids = MeshMaterial::bake(mesh, *sdf, resolution, 2048, files.texture, 3);
        const char* position[] = {"mat_px", "mat_py", "mat_pz"};
        const char* gradient[] = {"mat_bx", "mat_by", "mat_bz"};
        const openvdb::Coord cell(resolution / 2);
        V3 redPosition, greenPosition, greenGradient;
        for (int i = 0; i < 3; ++i)
        {
            auto p = channel(grids, position[i]), b = channel(grids, gradient[i]);
            ASSERT_TRUE(p && b && p->tree().isValueOn(cell) && b->tree().isValueOn(cell));
            redPosition[i] = p->tree().getValue(cell).x();
            greenPosition[i] = p->tree().getValue(cell).y();
            greenGradient[i] = b->tree().getValue(cell).y();
        }
        EXPECT_LT((redPosition + tangent * (1.2 * width)).length(), .035);
        if (halfGap < .01)
        {
            EXPECT_LT(std::abs(greenPosition.dot(normal)), .1);
            EXPECT_LT(std::abs(greenGradient.dot(normal) + 1.1), .04);
        }
        else if (halfGap < .05)
        {
            // At 3% spread the position ridge is halfway between its limits.
            // The two normal regressors are proportional, so their coefficients
            // obey p_n / b_n = halfGap * ridge_gradient / ridge_position.
            const double ratio = halfGap * 1.e-3 / (.5 * (1.e-3 + 1.e-7));
            EXPECT_LT(std::abs(greenGradient.dot(normal) + 1.1), .04);
            EXPECT_LT(std::abs(greenPosition.dot(normal) - ratio * greenGradient.dot(normal)), .005);
        }
        else
            EXPECT_LT(std::abs(halfGap * greenPosition.dot(normal) + 1.1), .04);
    }
}

CPU_TEST(MeshMaterialBakeResidualCovariance)
{
    openvdb::initialize();
    // Height 1/2 gives twice as much area to each Y face as to each side.
    const auto sdf = zeroMean();
    const double weight[] = {.25, .25, .125, .125, .125, .125};
    const std::array<uint8_t, 3> a{128, 63, 220}, b{128, 205, 70}, c{62, 170, 140}, d{193, 89, 175};
    const CubeAtlas::FaceColors cases[] = {
        {a, a, a, a, a, a}, // Zero covariance.
        {a, a, b, b, b, b}, // Rank one, constant R and negatively correlated G/B.
        {a, b, c, d, d, b}, // Some variation is explained by the normal.
    };
    for (const auto& colors : cases)
    {
        const CubeAtlas files(false, .5, &colors);
        const MeshDistanceField mesh(files.obj, true);
        const auto grids = MeshMaterial::bake(mesh, *sdf, 1, 32, files.texture, -1, true);
        ASSERT_TRUE(channel(grids, "mat_noise_diag") && channel(grids, "mat_noise_lower"));
        EXPECT_TRUE(!channel(grids, "mat_rm") && !channel(grids, "mat_noise_rm"));
        EXPECT_TRUE(!(*channel(grids, "mat_albedo"))["material_pbr_version"]);
        auto read = [&](const char* name) { return V3(channel(grids, name)->tree().getValue(openvdb::Coord(0))); };
        const V3 diag = read("mat_noise_diag"), lower = read("mat_noise_lower");
        const V3 rows[] = {{diag.x(), 0., 0.}, {lower.x(), diag.y(), 0.}, {lower.y(), lower.z(), diag.z()}};
        // Integrate the residual of the actual regularized predictor over the six
        // faces. Using the full texture covariance would count the slopes twice.
        double expected[3][3] = {};
        for (int f = 0; f < 6; ++f)
        {
            V3 u;
            for (int k = 0; k < 3; ++k)
            {
                const double s = colors[f][k] / 255.;
                const double linear = std::pow((s + .055) / 1.055, 2.4);
                u[k] = std::log(linear / (1. - linear));
            }
            const V3 n = normals[f];
            const V3 e = u - read("mat_u0") - read("mat_bx") * n.x() - read("mat_by") * n.y() - read("mat_bz") * n.z();
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j <= i; ++j)
                    expected[i][j] += weight[f] * e[i] * e[j];
        }
        for (int i = 0; i < 3; ++i)
        {
            EXPECT_GE(diag[i], 0.);
            for (int j = 0; j <= i; ++j)
                EXPECT_LT(std::abs(rows[i].dot(rows[j]) - expected[i][j]), 2.e-6) << "covariance " << i << "," << j;
        }
        if (colors[0] == colors[1] && colors[0] == colors[2])
            EXPECT_LT(diag.length() + lower.length(), 1.e-7);
    }
}

CPU_TEST(MeshMaterialBakePBRResidualCovariance)
{
    openvdb::initialize();
    const auto sdf = zeroMean();
    // Scalar maps use the linear red channel. The other channels are deliberately different.
    const CubeAtlas::FaceColors roughness = {{{41, 0, 255}, {79}, {120}, {203}, {198}, {117}}};
    const CubeAtlas::FaceColors metallic = {{{229, 255, 0}, {191}, {45}, {138}, {80}, {81}}};
    const CubeAtlas::FaceColors rgb = {{{135, 102, 198}, {198, 147, 85}, {109, 179, 72}, {91, 209, 173}, {76, 144, 192}, {194, 176, 103}}};
    const CubeAtlas rough(false, .5, &roughness), metal(false, .5, &metallic);
    const double weight[] = {.25, .25, .125, .125, .125, .125};
    for (bool constantRGB : {false, true})
    {
        // Constant RGB forces the first three Cholesky pivots to zero while the RM block remains full rank.
        auto colors = rgb;
        if (constantRGB) colors.fill(rgb[0]);
        const CubeAtlas files(false, .5, &colors);
        const MeshDistanceField mesh(files.obj, true);
        const auto grids = MeshMaterial::bake(mesh, *sdf, 1, 32, files.texture, -1, true, rough.texture, metal.texture);
        for (const char* name : {"mat_noise_diag", "mat_noise_lower", "mat_noise_r", "mat_noise_m", "mat_noise_rm",
                                 "mat_rm", "mat_rm_u0", "mat_rm_bx", "mat_rm_by", "mat_rm_bz"})
            ASSERT_TRUE(bool(channel(grids, name))) << name;
        auto read = [&](const char* name) { return V3(channel(grids, name)->tree().getValue(openvdb::Coord(0))); };
        const V3 d = read("mat_noise_diag"), l = read("mat_noise_lower");
        const V3 r = read("mat_noise_r"), m = read("mat_noise_m"), rm = read("mat_noise_rm");
        const double L[5][5] = {{d.x()}, {l.x(), d.y()}, {l.y(), l.z(), d.z()},
                                {r.x(), r.y(), r.z(), rm.x()}, {m.x(), m.y(), m.z(), rm.y(), rm.z()}};
        // Integrate directly over the faces, independently of both the fitter and its moment calculation.
        double expected[5][5] = {}, mean[5] = {}, bias[5] = {};
        for (int f = 0; f < 6; ++f)
        {
            const V3 n = normals[f];
            const V3 a = read("mat_u0") + read("mat_bx") * n.x() + read("mat_by") * n.y() + read("mat_bz") * n.z();
            const V3 b = read("mat_rm_u0") + read("mat_rm_bx") * n.x() + read("mat_rm_by") * n.y() + read("mat_rm_bz") * n.z();
            double e[5] = {};
            for (int i = 0; i < 5; ++i)
            {
                const double linear = i < 3 ? std::pow((colors[f][i] / 255. + .055) / 1.055, 2.4)
                                            : (i == 3 ? roughness : metallic)[f][0] / 255.;
                mean[i] += weight[f] * linear;
                e[i] = std::log(linear / (1. - linear)) - (i < 3 ? a[i] : b[i - 3]);
                bias[i] += weight[f] * e[i];
                for (int j = 0; j <= i; ++j)
                    expected[i][j] += weight[f] * e[i] * e[j];
            }
        }
        for (int i = 0; i < 5; ++i)
        {
            EXPECT_LT(std::abs((i < 3 ? read("mat_albedo")[i] : read("mat_rm")[i - 3]) - mean[i]), 1.e-6);
            EXPECT_LT(std::abs(bias[i]), 1.e-6);
            EXPECT_GE(L[i][i], 0.);
            for (int j = 0; j <= i; ++j)
            {
                double actual = 0.;
                for (int k = 0; k <= j; ++k) actual += L[i][k] * L[j][k];
                EXPECT_LT(std::abs(actual - expected[i][j]), 2.e-6) << "PBR covariance " << i << "," << j;
            }
        }
        EXPECT_GT(read("mat_rm_bx").x(), .7);
        EXPECT_LT(read("mat_rm_by").y(), -.5);
    }
}

CPU_TEST(MeshMaterialBakePBRMapOptions)
{
    openvdb::initialize();
    const auto sdf = zeroMean();
    const CubeAtlas files;
    const MeshDistanceField mesh(files.obj, true);
    EXPECT_THROW(MeshMaterial::bake(mesh, *sdf, 1, 32, files.texture, 1, false, files.texture, {}));
    EXPECT_THROW(MeshMaterial::bake(mesh, *sdf, 1, 32, files.texture, 1, false, {}, files.texture));
    const auto grids = MeshMaterial::bake(mesh, *sdf, 1, 32, files.texture, 1, false, files.texture, files.texture);
    EXPECT_TRUE(channel(grids, "mat_rm_layer") && !channel(grids, "mat_rm_py"));
    EXPECT_TRUE(!channel(grids, "mat_noise_diag") && !channel(grids, "mat_noise_rm"));
    EXPECT_EQ(channel(grids, "mat_albedo")->metaValue<int32_t>("material_pbr_version"), 1);
    EXPECT_TRUE(!(*channel(grids, "mat_albedo"))["material_noise_version"]);
}

CPU_TEST(MeshMaterialBakeSpatialLayout)
{
    const CubeAtlas files(true);
    MeshSDF::BakeOptions options;
    auto& mat = options.material.emplace();
    mat.resolution = 5;
    mat.albedo = files.texture;
    mat.layerAxis = "xyz";
    mat.noise = true;
    mat.roughnessMap = files.texture;
    mat.metallicMap = files.texture;
    auto& lod = options.lod.emplace();
    lod.coarseResolution = 4;
    lod.coarseMaterialResolution = 2;
    lod.spatialFit = true;
    MeshSDF::bake(files.obj, files.output, 16, .125, options);
    openvdb::io::File file(files.output.string());
    file.open();
    auto mean = file.readGrid("mean_L1");
    EXPECT_EQ(mean->metaValue<int32_t>("gpis.spatialVersion"), 1);
    for (const char* name : {"precision_diag_L1", "precision_off_L1"})
    {
        auto grid = openvdb::gridPtrCast<openvdb::Vec3SGrid>(file.readGrid(name));
        ASSERT_TRUE(grid && grid->transform() == mean->transform());
        EXPECT_EQ(grid->activeVoxelCount(), 64u);
    }
    for (std::string suffix : {"", "_L1"})
    {
        auto albedo = openvdb::gridPtrCast<openvdb::Vec3SGrid>(file.readGrid("mat_albedo" + suffix));
        EXPECT_EQ(albedo->metaValue<int32_t>("material_version"), 2);
        EXPECT_EQ(albedo->metaValue<int32_t>("material_noise_version"), 1);
        EXPECT_EQ(albedo->metaValue<int32_t>("material_pbr_version"), 1);
        EXPECT_EQ(albedo->metaValue<int32_t>("material_resolution"), suffix.empty() ? 5 : 2);
        for (const char* channel : {"mat_px", "mat_py", "mat_pz", "mat_noise_diag", "mat_noise_lower", "mat_noise_r",
                                    "mat_noise_m", "mat_noise_rm", "mat_rm", "mat_rm_u0", "mat_rm_c", "mat_rm_bx",
                                    "mat_rm_by", "mat_rm_bz", "mat_rm_px", "mat_rm_py", "mat_rm_pz"})
        {
            auto grid = openvdb::gridPtrCast<openvdb::Vec3SGrid>(file.readGrid(channel + suffix));
            ASSERT_TRUE(grid && grid->tree().hasSameTopology(albedo->tree()));
            EXPECT_TRUE(grid->transform() == albedo->transform());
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
    EXPECT_TRUE(!file.hasGrid("precision_diag_L1") && !file.hasGrid("precision_off_L1"));
    for (std::string suffix : {"", "_L1"})
    {
        EXPECT_TRUE(!file.hasGrid("mat_noise_diag" + suffix) && !file.hasGrid("mat_noise_lower" + suffix));
        EXPECT_TRUE(!(*file.readGridMetadata("mat_albedo" + suffix))["material_noise_version"]);
    }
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
