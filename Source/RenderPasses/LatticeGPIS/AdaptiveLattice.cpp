#include "TabulatedGPIS.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

using namespace Falcor;

namespace
{
// Keep in sync with AdaptiveLattice.slang. Units are W and dW/d(t/spacing).
struct Predictor
{
    float4 value, slope;
};

struct AdaptiveKernel
{
    float4 limits; // Local length (0 disables), two-step midpoint, four-step quarter and midpoint margins.
    Predictor mid2, quarter4, mid4;
};

using Row = std::vector<double>;

double inner(const Row& a, const Row& b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

// Match the tapered, finite support weights of varyingWeight() including
// the window derivative. Both endpoints and the predicted knot use the same
// coefficient indices. There is no dense GP or continuous-kernel assumption.
bool predict(double spacing, double radius, int steps, int knot, Predictor& predictor, float& margin)
{
    const int reach = int(std::ceil(radius / spacing));
    const int count = 2 * reach + steps + 1;
    auto jet = [&](int k)
    {
        std::array<Row, 2> w{Row(count), Row(count)};
        const double invTaper = 1. / std::min(.5, .5 * radius);
        for (int i = 0; i < count; ++i)
        {
            const double x = (k + reach - i) * spacing;
            const double v = std::clamp(invTaper * (radius - std::abs(x)), 0., 1.);
            const double window = v * v * (3. - 2. * v);
            const double g = .893243842 * std::sqrt(spacing) * std::exp(-x * x);
            w[0][i] = g * window;
            w[1][i] = spacing * g * (-2. * x * window - std::copysign(6. * invTaper * v * (1. - v), x));
        }
        return w;
    };

    auto left = jet(0), right = jet(steps), residual = jet(knot);
    const Row rows[4] = {std::move(left[0]), std::move(left[1]), std::move(right[0]), std::move(right[1])};
    // Orthogonalize the four observed rows A. Accumulate the same operations
    // in T so Q = T A and the conditional predictor is B Q^T T.
    Row q[4];
    double transform[4][4] = {};
    for (int i = 0; i < 4; ++i)
    {
        q[i] = rows[i];
        transform[i][i] = 1.;
        for (int j = 0; j < i; ++j)
        {
            double d = inner(q[i], q[j]);
            for (int k = 0; k < count; ++k) q[i][k] -= d * q[j][k];
            for (int k = 0; k < 4; ++k) transform[i][k] -= d * transform[j][k];
        }
        double norm = std::sqrt(inner(q[i], q[i]));
        if (!(norm > 1.e-9)) return false;
        for (double& v : q[i]) v /= norm;
        for (double& v : transform[i]) v /= norm;
    }
    for (int i = 0; i < 2; ++i)
    {
        double weights[4] = {};
        for (int j = 0; j < 4; ++j)
        {
            double d = inner(residual[i], q[j]);
            for (int k = 0; k < 4; ++k) weights[k] += d * transform[j][k];
        }
        float4& coeff = i == 0 ? predictor.value : predictor.slope;
        for (int j = 0; j < 4; ++j)
        {
            coeff[j] = float(weights[j]);
            // Estimate residuals with the rounded predictor used on the GPU.
            for (int k = 0; k < count; ++k) residual[i][k] -= double(coeff[j]) * rows[j][k];
        }
    }

    // Include the shared knot and both adjacent Bezier controls. For two
    // steps bound every unconditioned Box-Muller coefficient by 6.2. For
    // four steps use 4.25 standard deviations (9 one-sided tails < 1e-4
    // for a fixed candidate with ideal Gaussian coefficients).
    double error = 0.;
    for (double c : {-1./3., 0., 1./3.})
    {
        double sum = 0.;
        for (int k = 0; k < count; ++k)
        {
            double r = residual[0][k] + c * residual[1][k];
            sum += steps == 2 ? std::abs(r) : r*r;
        }
        error = std::max(error, steps == 2 ? 6.2 * sum : 4.25 * std::sqrt(sum));
    }
    margin = float(error);
    return std::isfinite(margin);
}
}

ref<Buffer> TabulatedGPIS::buildAdaptiveKernels(ref<Device> device, float spacingInEll, float radiusInEll) const
{
    // Cache the two length plateaus available from each object's header.
    // Other lengths, varying cells, and unresolved stencils use the fine path.
    AdaptiveKernel kernels[4] = {};
    bool enabled = false;
    for (uint32_t i = 0; i < mHeader.objectCount; ++i)
    {
        const auto& h = mObjects[i].header;
        float step = spacingInEll * h.minEll;
        if (!mObjects[i].mayHaveConstantEll || std::sqrt(3.) * h.voxelWidth <= 2. * step) continue;
        for (int j = 0; j < 2; ++j)
        {
            const float ell = j ? h.maxEll : h.minEll;
            const double s = double(step) / ell;
            if (radiusInEll / s > 32768.) continue;
            auto& p = kernels[2*i+j];
            if (predict(s, radiusInEll, 2, 1, p.mid2, p.limits.y) &&
                predict(s, radiusInEll, 4, 1, p.quarter4, p.limits.z) &&
                predict(s, radiusInEll, 4, 2, p.mid4, p.limits.w))
            {
                p.limits.x = ell;
                enabled = true;
            }
        }
    }
    if (!enabled) return nullptr;
    return device->createStructuredBuffer(sizeof(AdaptiveKernel), 4, ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, kernels);
}
