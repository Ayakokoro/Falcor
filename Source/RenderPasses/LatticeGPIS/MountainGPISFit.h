#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace MountainGPIS
{
struct WindowMoments
{
    double variance = 0.0;
    std::array<std::array<double, 3>, 3> covariance = {}; // [lag][axis]
    std::array<std::array<std::size_t, 3>, 3> counts = {};
};

namespace detail
{
using Shape = std::array<int, 3>;

struct PairSums
{
    double a = 0.0, b = 0.0, product = 0.0;
    std::size_t count = 0;

    double covariance() const
    {
        if (!count) return 0.0;
        double inv = 1.0 / double(count);
        return (product - a * (b * inv)) * inv;
    }
};

struct WindowSums
{
    PairSums zero;
    std::array<std::array<PairSums, 3>, 3> pairs = {};

    WindowMoments finish() const
    {
        WindowMoments result;
        result.variance = std::max(0.0, zero.covariance());
        for (int r = 0; r < 3; ++r)
            for (int axis = 0; axis < 3; ++axis)
            {
                result.covariance[r][axis] = pairs[r][axis].covariance();
                result.counts[r][axis] = pairs[r][axis].count;
            }
        return result;
    }
};

inline void validateWindow(const float* residual, Shape shape, Shape lower, Shape upper, Shape lags, int minSize)
{
    for (int a = 0; a < 3; ++a)
        if (!residual || lower[a] < 0 || upper[a] > shape[a] || upper[a] - lower[a] < minSize || lags[a] < 0)
            throw std::invalid_argument("Invalid mountain residual window, grid or lag.");
}

// Accumulate uncentered moments so positions from multiple quadrature phases can be
// pooled before subtracting the two overlap means.
inline void accumulate(WindowSums& result, const float* data, Shape shape, Shape lower, Shape upper, Shape lags)
{
    const std::array<std::size_t, 3> stride = {1, std::size_t(shape[0]), std::size_t(shape[0]) * shape[1]};
    auto accumulatePair = [&](PairSums& sums, int axis, int lag)
    {
        if (upper[axis] - lower[axis] <= lag) return;
        Shape end = upper;
        end[axis] -= lag;
        double left = 0.0, right = 0.0, product = 0.0;
        const auto offset = lag * stride[axis];
        for (int z = lower[2]; z < end[2]; ++z)
            for (int y = lower[1]; y < end[1]; ++y)
            {
                const float* row = data + z * stride[2] + y * stride[1];
                for (int x = lower[0]; x < end[0]; ++x)
                {
                    double a = row[x], b = row[x + offset];
                    left += a;
                    right += b;
                    product += a * b;
                }
            }
        sums.count += std::size_t(end[0] - lower[0]) * (end[1] - lower[1]) * (end[2] - lower[2]);
        sums.a += left;
        sums.b += right;
        sums.product += product;
    };
    accumulatePair(result.zero, 0, 0);
    for (int r = 0; r < 3; ++r)
        for (int a = 0; a < 3; ++a) accumulatePair(result.pairs[r][a], a, lags[r]);
}
} // namespace detail

/** Population moments of the explicitly provided samples (no periodic wrapping). */
inline WindowMoments windowMoments(const float* data, detail::Shape shape, detail::Shape lower, detail::Shape upper, detail::Shape lags)
{
    detail::validateWindow(data, shape, lower, upper, lags, 1);
    detail::WindowSums sums;
    detail::accumulate(sums, data, shape, lower, upper, lags);
    return sums.finish();
}

/** Spatial moments of the continuous trilinear residual using all complete cells
    within the half-open node window [lower,upper). Integer cell lags preserve
    the interpolation phase. The product of two trilinears is at most quadratic
    on each axis, so two Gauss points per axis integrate the covariance exactly. */
inline WindowMoments continuousWindowMoments(const float* data, detail::Shape shape, detail::Shape lower,
                                            detail::Shape upper, detail::Shape lags)
{
    detail::validateWindow(data, shape, lower, upper, lags, 2);
    detail::Shape cells;
    for (int a = 0; a < 3; ++a) cells[a] = upper[a] - lower[a] - 1;
    const std::size_t strideZ = std::size_t(shape[0]) * shape[1];
    std::vector<float> phaseSamples(std::size_t(cells[0]) * cells[1] * cells[2]);
    detail::WindowSums sums;
    // (1 +/- 1/sqrt(3))/2. Each tensor-product Gauss point has the same weight.
    const double phases[2] = {0.21132486540518711775, 0.78867513459481288225};
    for (double fz : phases)
        for (double fy : phases)
            for (double fx : phases)
            {
                const double w00 = (1.0 - fy) * (1.0 - fz), w10 = fy * (1.0 - fz);
                const double w01 = (1.0 - fy) * fz, w11 = fy * fz;
                float* dst = phaseSamples.data();
                for (int z = lower[2]; z < upper[2] - 1; ++z)
                    for (int y = lower[1]; y < upper[1] - 1; ++y)
                    {
                        const float* row = data + z * strideZ + std::size_t(y) * shape[0] + lower[0];
                        auto yz = [&](int x) {
                            return w00 * row[x] + w10 * row[x + shape[0]] +
                                   w01 * row[x + strideZ] + w11 * row[x + strideZ + shape[0]];
                        };
                        double left = yz(0);
                        for (int x = 0; x < cells[0]; ++x)
                        {
                            double right = yz(x + 1);
                            *dst++ = float(left + (right - left) * fx);
                            left = right;
                        }
                    }
                detail::accumulate(sums, phaseSamples.data(), cells, {0,0,0}, cells, lags);
            }
    return sums.finish();
}
}
