#include "Testing/UnitTest.h"
#include <algorithm>
#include <cmath>

namespace Falcor
{
GPU_TEST(MeshGPISConditionedGradient)
{
    constexpr uint32_t sampleCount = 65536;
    const float3 base(.25f, -.75f, .5f), oblique = normalize(float3(1.f, -2.f, 2.f));
    const float3 diag(3.f, 1.5f, .75f), off(.75f, -.5f, .125f), pole(0.f, 0.f, 1.f), zero(0.f);
    constexpr float slope = -.375f;
    struct Case
    {
        const char* name;
        float3 axis, diagonal, offDiagonal;
        float variance;
    };
    const Case cases[] = {
        {"oblique anisotropic", oblique, diag, off, .375f},
        {"zero variance", oblique, diag, off, 0.f},
        {"zero axial precision", pole, float3(2.f, 1.f, 0.f), float3(-.5f, 0.f, 0.f), .5f},
        {"rank one transverse", pole, float3(1.f, 1.f, 2.f), float3(1.f, 0.f, 0.f), .5f},
        {"only axial", pole, float3(0.f, 0.f, 2.f), zero, 1.f},
        {"zero tensor", oblique, zero, zero, 1.f},
    };

    ctx.createProgram("Tests/Rendering/MeshGPISConditionedGradient.cs.slang");
    ctx.allocateStructuredBuffer("result", sampleCount);
    auto cb = ctx["CB"];
    cb["gBaseGradient"] = base;
    cb["gAxialSlope"] = slope;
    for (const auto& c : cases)
    {
        const auto& d = c.axis;
        const auto& a = c.diagonal;
        const auto& b = c.offDiagonal;
        cb["gAxis"] = d;
        cb["gDiagonal"] = a;
        cb["gOffDiagonal"] = b;
        cb["gVariance"] = c.variance;
        ctx.runProgram(sampleCount);
        const auto samples = ctx.readBuffer<float4>("result");

        // Independent world-space conditioning reference. No tangent frame or matrix square root is needed.
        const double q[3][3] = {{a.x, b.x, b.y}, {b.x, a.y, b.z}, {b.y, b.z, a.z}};
        double qd[3] = {}, axial = 0., residual = slope;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j) qd[i] += q[i][j] * d[j];
            axial += qd[i] * d[i];
            residual -= double(base[i]) * d[i];
        }
        double mean[3], cov[3][3];
        for (int i = 0; i < 3; ++i)
        {
            const double gain = axial > 0. ? qd[i] / axial : d[i];
            mean[i] = base[i] + gain * residual;
            for (int j = 0; j < 3; ++j) cov[i][j] = c.variance * (q[i][j] - gain * qd[j]);
        }

        const bool slopesMatch = std::all_of(samples.begin(), samples.end(), [=](const float4& g) {
            return std::abs(g.w - slope) < 2.e-6f;
        });
        EXPECT_TRUE_MSG(slopesMatch, c.name);

        // Check the exact four-point rule, then the Gaussian draws with six standard errors of tolerance.
        for (uint32_t start : {0u, 4u})
        {
            const uint32_t n = start == 0 ? 4 : sampleCount - start;
            const double tol = start == 0 ? 0. : 6. / std::sqrt(double(n));
            double sum[3] = {}, products[3][3] = {};
            for (uint32_t k = start; k < start + n; ++k)
            {
                const auto& g = samples[k];
                for (int i = 0; i < 3; ++i)
                {
                    sum[i] += g[i];
                    for (int j = 0; j <= i; ++j) products[i][j] += double(g[i]) * g[j];
                }
            }
            for (int i = 0; i < 3; ++i)
            {
                const auto msg = fmt::format("{} ({} samples, component {})", c.name, n, i);
                EXPECT_LT_MSG(std::abs(sum[i] / n - mean[i]), 3.e-6 + tol * std::sqrt(cov[i][i]), msg);
                for (int j = 0; j <= i; ++j)
                {
                    const double actual = products[i][j] / n - (sum[i] / n) * (sum[j] / n);
                    const double sd = std::sqrt(cov[i][i] * cov[j][j] + cov[i][j] * cov[i][j]);
                    EXPECT_LT_MSG(std::abs(actual - cov[i][j]), 5.e-6 + tol * sd, fmt::format("{} cov[{},{}]", msg, i, j));
                }
            }
        }
    }
}
} // namespace Falcor
