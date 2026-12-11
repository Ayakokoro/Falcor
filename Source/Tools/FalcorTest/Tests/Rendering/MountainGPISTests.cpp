#include "Testing/UnitTest.h"
#include "Core/Platform/OS.h"
#include "DensityGridUtils.h"
#include "MountainGPISBake.h"
#include "MountainGPISFit.h"
#include <array>
#include <cmath>
#include <fstream>
#include <vector>

namespace Falcor
{
CPU_TEST(MountainGPISPlane)
{
    struct Files
    {
        std::filesystem::path mesh, asset;
        ~Files()
        {
            std::error_code ec;
            std::filesystem::remove(mesh, ec);
            std::filesystem::remove(asset, ec);
        }
    };
    const auto base = std::filesystem::temp_directory_path() / getTempFilePath().filename();
    Files files{base.string() + ".obj", base.string() + ".vdb"};
    {
        std::ofstream obj(files.mesh);
        obj << "v -2 -1 -2\nv 2 -1 -2\nv 2 -1 2\nv -2 -1 2\n"
               "v -2 1 -2\nv 2 1 -2\nv 2 1 2\nv -2 1 2\n"
               "f 1 2 3 4\nf 5 8 7 6\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n";
        ASSERT_TRUE(obj.good());
    }
    constexpr float sigma = 0.025f, ell = 0.1f;
    MountainGPIS::bake(files.mesh, files.asset, 0.0625f, sigma, ell);
    auto fine = GPISDensity::readFloatGrid(files.asset, "mean_L0");
    auto coarse = GPISDensity::readFloatGrid(files.asset, "mean_L1");
    auto amplitude = GPISDensity::readFloatGrid(files.asset, "sigma_L1");
    auto length = GPISDensity::readFloatGrid(files.asset, "ell_L1");
    // Well inside the flat top face, both outside and inside the signed volume.
    for (int z = -2; z <= 2; ++z)
        for (int x = -2; x <= 2; ++x)
            for (int y = -1; y <= 1; ++y)
            {
                const auto ijk = coarse->transform().worldToIndexCellCentered(openvdb::Vec3d(0.125*x, 1.0+0.125*y, 0.125*z));
                const auto p = coarse->transform().indexToWorld(ijk);
                const auto ijkFine = fine->transform().worldToIndexCellCentered(p);
                EXPECT_LT(std::abs(fine->tree().getValue(ijkFine) - (p.y()-1.0)), 1.e-5);
                EXPECT_LT(std::abs(coarse->tree().getValue(ijk) - (p.y()-1.0)), 2.e-5);
                EXPECT_LT(std::abs(amplitude->tree().getValue(ijk) - sigma), 0.01f * sigma);
                EXPECT_LT(std::abs(length->tree().getValue(ijk) - ell), 0.03f * ell);
            }
}

CPU_TEST(MountainGPISCosineResidual)
{
    const std::array<int, 3> shape{20, 24, 12}, lo{2, 3, 1}, hi{18, 19, 10}, lags{1, 2, 4};
    const std::array<double, 4> cosine{1, 0, -1, 0}; // cos(pi*k/2)
    constexpr double amplitude = 0.03125;
    std::vector<float> samples(shape[0] * shape[1] * shape[2]);
    // An integer number of periods in the transverse direction makes each pair mean
    // exact, even when the estimator drops (rather than wraps) pairs at a block edge.
    for (int z = 0; z < shape[2]; ++z)
        for (int y = 0; y < shape[1]; ++y)
            for (int x = 0; x < shape[0]; ++x)
                samples[x + shape[0] * (y + shape[1] * z)] = float(0.75 + amplitude * cosine[(x+y)%4]);
    const auto stats = MountainGPIS::windowMoments(samples.data(), shape, lo, hi, lags);
    constexpr double variance = amplitude * amplitude / 2.0;
    EXPECT_LT(std::abs(stats.variance - variance), 1.e-11);
    for (size_t i = 0; i < lags.size(); ++i)
        for (int axis = 0; axis < 3; ++axis)
        {
            size_t count = 1;
            for (int d = 0; d < 3; ++d)
                count *= hi[d] - lo[d] - (d == axis ? lags[i] : 0);
            EXPECT_EQ(stats.counts[i][axis], count);
            const double correlation = axis == 2 ? 1.0 : cosine[lags[i]%4];
            EXPECT_LT(std::abs(stats.covariance[i][axis] - correlation * variance), 1.e-11);
        }
}

CPU_TEST(MountainGPISContinuousResidual)
{
    const std::array<int, 3> shape{16, 14, 12}, lo{1, 2, 1}, hi{14, 13, 11}, lags{1, 2, 4};
    constexpr double amplitude = 0.125;
    std::vector<float> samples(shape[0] * shape[1] * shape[2]);
    for (int z = 0; z < shape[2]; ++z)
        for (int y = 0; y < shape[1]; ++y)
            for (int x = 0; x < shape[0]; ++x)
                samples[x + shape[0] * (y + shape[1] * z)] = float(0.75 + ((x + y) % 2 ? -amplitude : amplitude));

    // Inside a cell, the centered trilinear interpolant is +/- A*(1-2u)*(1-2v).
    // Each squared factor integrates to 1/3. Nodal variance would instead give A².
    constexpr double variance = amplitude * amplitude / 9.0;
    const auto stats = MountainGPIS::continuousWindowMoments(samples.data(), shape, lo, hi, lags);
    EXPECT_LT(std::abs(stats.variance - variance), 1.e-7);
    for (size_t i = 0; i < lags.size(); ++i)
        for (int axis = 0; axis < 3; ++axis)
        {
            size_t count = 8; // quadrature points per cell
            for (int d = 0; d < 3; ++d)
                count *= hi[d] - lo[d] - 1 - (d == axis ? lags[i] : 0);
            EXPECT_EQ(stats.counts[i][axis], count);
            const double sign = axis != 2 && lags[i] % 2 ? -1.0 : 1.0;
            EXPECT_LT(std::abs(stats.covariance[i][axis] - sign * variance), 1.e-7);
        }
}
}
