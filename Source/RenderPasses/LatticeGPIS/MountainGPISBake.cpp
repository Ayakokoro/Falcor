#include "MountainGPISBake.h"
#include "MountainGPISFit.h"
#include "MeshDistanceField.h"
#include "MeshGPISLOD.h"
#include "VDBAssetWriter.h"
#include "Core/Error.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <tbb/parallel_for.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/openvdb.h>
#include <openvdb/tools/Dense.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

using Falcor::float3;

namespace MountainGPIS
{
namespace
{
using Shape = std::array<int, 3>;

size_t volume(Shape n)
{
    size_t count = 1;
    for (int dim : n)
    {
        FALCOR_CHECK(dim > 0 && size_t(dim) <= std::vector<float>().max_size() / count, "Mountain GP grid exceeds addressable memory.");
        count *= dim;
    }
    return count;
}

size_t index(Shape n, int x, int y, int z) { return x + size_t(n[0]) * (y + size_t(n[1]) * z); }

struct Grid
{
    explicit Grid(Shape dims) : n(dims), data(volume(dims)) {}
    Shape n;
    std::vector<float> data;
};

// Linear interpolation weights of the destination basis at a source coordinate, with exact endpoint ownership.
struct LinearSample
{
    int i;
    double t;
};

LinearSample sampleCoordinate(double coordinate, int nodes)
{
    coordinate = std::clamp(coordinate, 0., double(nodes - 1));
    const int i = std::min(int(coordinate), nodes - 2);
    return {i, coordinate - i};
}

// Assemble the two nonzero entries of each projection row on the original fine nodes.
Grid projectToAxis(const Grid& input, int axis, int m)
{
    const int count = input.n[axis];
    Shape dims = input.n;
    dims[axis] = m;
    Grid output(dims);
    std::vector<LinearSample> samples(count);
    std::vector<double> diagonal(m), offDiagonal(m), factor(m);
    for (int j = 0; j < count; ++j)
    {
        const auto s = sampleCoordinate(double(j) * (m - 1) / (count - 1), m);
        samples[j] = s;
        diagonal[s.i] += (1. - s.t) * (1. - s.t);
        diagonal[s.i + 1] += s.t * s.t;
        offDiagonal[s.i] += (1. - s.t) * s.t;
    }
    for (int i = 1; i < m; ++i)
    {
        factor[i] = offDiagonal[i - 1] / diagonal[i - 1];
        diagonal[i] -= factor[i] * offDiagonal[i - 1];
    }
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const size_t srcStride = axis == 0 ? 1 : (axis == 1 ? input.n[0] : size_t(input.n[0]) * input.n[1]);
    const size_t dstStride = axis == 0 ? 1 : (axis == 1 ? dims[0] : size_t(dims[0]) * dims[1]);
    tbb::parallel_for(
        size_t(0),
        size_t(dims[u]) * dims[v],
        [&](size_t line)
        {
            Shape p{};
            p[u] = int(line % dims[u]);
            p[v] = int(line / dims[u]);
            const float* src = input.data.data() + index(input.n, p[0], p[1], p[2]);
            float* dst = output.data.data() + index(dims, p[0], p[1], p[2]);
            std::vector<double> rhs(m);
            for (int j = 0; j < count; ++j)
            {
                const auto s = samples[j];
                const double value = src[j * srcStride];
                rhs[s.i] += (1. - s.t) * value;
                rhs[s.i + 1] += s.t * value;
            }
            for (int j = 1; j < m; ++j)
                rhs[j] -= factor[j] * rhs[j - 1];
            rhs[m - 1] /= diagonal[m - 1];
            for (int j = m - 2; j >= 0; --j)
                rhs[j] = (rhs[j] - offDiagonal[j] * rhs[j + 1]) / diagonal[j];
            for (int j = 0; j < m; ++j)
                dst[j * dstStride] = float(rhs[j]);
        }
    );
    return output;
}

// The trilinear design matrix is a tensor product. Apply the three 1D least-squares
// projections in turn to get the minimizer over *all* fine nodes, including boundaries.
Grid projectAxis(const Grid& input, int axis, int target)
{
    if (!target) target = input.n[axis] / 2 + 1;
    if (input.n[axis] - 1 != 2 * (target - 1)) return projectToAxis(input, axis, target);
    Shape n = input.n;
    n[axis] = n[axis] / 2 + 1;
    Grid output(n);
    const int m = n[axis];
    std::vector<double> invPivot(m);
    for (int i = 0; i < m; ++i)
    {
        const double diagonal = i == 0 || i == m - 1 ? 1.25 : 1.5;
        invPivot[i] = 1.0 / (diagonal - (i ? 0.0625 * invPivot[i - 1] : 0.0));
    }
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const size_t srcStride = axis == 0 ? 1 : (axis == 1 ? input.n[0] : size_t(input.n[0]) * input.n[1]);
    const size_t dstStride = axis == 0 ? 1 : (axis == 1 ? n[0] : size_t(n[0]) * n[1]);
    tbb::parallel_for(size_t(0), size_t(n[u]) * n[v], [&](size_t line)
    {
        Shape p = {};
        p[u] = int(line % n[u]);
        p[v] = int(line / n[u]);
        const float* src = input.data.data() + index(input.n, p[0], p[1], p[2]);
        float* dst = output.data.data() + index(n, p[0], p[1], p[2]);
        std::vector<double> rhs(m);
        for (int i = 0; i < m; ++i)
        {
            size_t center = size_t(2 * i) * srcStride;
            double value = src[center];
            if (i > 0) value += 0.5 * src[center - srcStride] - 0.25 * rhs[i - 1];
            if (i + 1 < m) value += 0.5 * src[center + srcStride];
            rhs[i] = value * invPivot[i];
        }
        for (int i = m - 2; i >= 0; --i) rhs[i] -= 0.25 * invPivot[i] * rhs[i + 1];
        for (int i = 0; i < m; ++i) dst[size_t(i) * dstStride] = float(rhs[i]);
    });
    return output;
}

// Coordinates belong to a grid refined by 'stride' from the input nodes. The last
// interpolation interval may be shorter when the statistics windows do not divide the grid.
float interpolate(const Grid& grid, Shape p, Shape domain, int stride)
{
    size_t offset = 0;
    const std::array<size_t, 3> strides = {1, size_t(grid.n[0]), size_t(grid.n[0]) * grid.n[1]};
    float f[3];
    for (int a = 0; a < 3; ++a)
    {
        int i = std::min(p[a] / stride, grid.n[a] - 2);
        int lo = i * stride;
        f[a] = float(p[a] - lo) / float(std::min(lo + stride, domain[a] - 1) - lo);
        offset += size_t(i) * strides[a];
    }
    auto row = [&](size_t j)
    {
        float a = grid.data[j], b = grid.data[j + 1];
        return a + (b - a) * f[0];
    };
    float a = row(offset), b = row(offset + strides[1]);
    float c = row(offset + strides[2]), d = row(offset + strides[2] + strides[1]);
    float bottom = a + (b - a) * f[1], top = c + (d - c) * f[1];
    return bottom + (top - bottom) * f[2];
}

struct KernelCurve
{
    float ell;
    double variance;
    std::array<double, 3> cov;
};

// Unit-amplitude coefficient weight from varyingWeight() in LatticeNoise.slang.
double weight(double d, double spacing, double ell, double radius)
{
    const double x = d / ell, invTaper = 1.0 / std::min(0.5, 0.5 * radius);
    const double v = std::clamp((radius - std::abs(x)) * invTaper, 0.0, 1.0);
    const double window = v * v * (3.0 - 2.0 * v);
    const double gaussian = 0.893243842 * std::sqrt(spacing / ell) * std::exp(-x * x);
    return gaussian * window;
}

// Average the covariance over the phase of the lattice. Evaluate the direct endpoint
// kernel used by UnifiedFlight::noiseAt: voxel boundaries can split a Hermite interval
// at any phase, so fitting a knot-only covariance would depend on arbitrary alignment.
KernelCurve kernelCurve(float ell, double voxel, double spacing, double radius, Shape lags)
{
    KernelCurve curve = {ell, 0.0, {}};
    constexpr int phases = 32;
    const double support = std::ceil(radius * ell / spacing);
    FALCOR_CHECK(support < double(INT32_MAX - 2), "Mountain GP kernel support exceeds lattice index range.");
    const int taps = int(support) + 1;
    for (int phase = 0; phase < phases; ++phase)
    {
        double s = spacing * (phase + 0.5) / phases;
        for (int i = -taps; i <= taps; ++i)
        {
            const double d = s - i * spacing;
            const double a = weight(d, spacing, ell, radius);
            curve.variance += a * a / phases;
            for (int r = 0; r < 3; ++r)
                curve.cov[r] += a * weight(d + lags[r] * voxel, spacing, ell, radius) / phases;
        }
    }
    FALCOR_CHECK(std::isfinite(curve.variance) && curve.variance > 0.0, "Mountain GP kernel is unresolved at the chosen lattice spacing.");
    return curve;
}

std::array<float, 2> fitWindow(const WindowMoments& moments, const KernelCurve& fine, float fineSigma,
                               const std::vector<KernelCurve>& candidates)
{
    const double sigma2 = double(fineSigma) * fineSigma;
    const double variance = sigma2 * fine.variance + moments.variance;
    if (moments.variance == 0.0) return {fineSigma, fine.ell};
    double best = std::numeric_limits<double>::infinity();
    const KernelCurve* match = &fine;
    // Sum squared covariance errors, weighting each directional estimate by its pair
    // count. The terms independent of the isotropic candidate can be dropped.
    std::array<double, 3> target = {}, counts = {};
    for (int r = 0; r < 3; ++r)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            const double count = double(moments.counts[r][axis]);
            counts[r] += count;
            target[r] += count * (sigma2 * fine.cov[r] + moments.covariance[r][axis]);
        }
        if (counts[r]) target[r] /= counts[r] * variance;
    }
    for (const KernelCurve& candidate : candidates)
    {
        double loss = 0.0;
        for (int r = 0; r < 3; ++r)
        {
            const double diff = candidate.cov[r] / candidate.variance - target[r];
            loss += counts[r] * diff * diff;
        }
        if (loss < best)
        {
            best = loss;
            match = &candidate;
        }
    }
    return {float(std::sqrt(variance / match->variance)), match->ell};
}

double sampleGrid(const Grid& g, LinearSample x, LinearSample y, LinearSample z)
{
    const size_t strideY = g.n[0], strideZ = strideY * g.n[1];
    const float* p = g.data.data() + index(g.n, x.i, y.i, z.i);
    auto row = [&](size_t offset) { return (1. - x.t) * p[offset] + x.t * p[offset + 1]; };
    const double a = (1. - y.t) * row(0) + y.t * row(strideY);
    const double b = (1. - y.t) * row(strideZ) + y.t * row(strideZ + strideY);
    return (1. - z.t) * a + z.t * b;
}

struct StatisticsWindow
{
    size_t index;
    Shape lo, hi; // fine CELL coordinates, half-open
};

constexpr int kWindowStride = 2; // coarse cells between parameter nodes
constexpr int kWindowRadius = 6; // fine cells on each side
constexpr int kStatsTile = 4;    // parameter nodes per tile axis

// For a tile of adjacent fits, compute moments of the real fine and coarse interpolants
// at the same eight Gauss points per fine cell. Two points per axis are exact for nested
// grids; on nonnested grids this is quadrature where a coarse basis knot cuts a fine cell.
// Summed volumes amortize the many overlapping windows and their shifted pair means.
void fitSurfaceTile(
    const Grid& fine,
    const Grid& mean,
    Shape start,
    double h,
    float sigma,
    const std::vector<KernelCurve>& curves,
    Shape lags,
    Grid& sigmaWindows,
    Grid& ellWindows
)
{
    const Shape size = fine.n, stats = sigmaWindows.n;
    std::vector<StatisticsWindow> windows;
    Shape lower = size, upper{};
    // A signed distance is 1-Lipschitz. Include every window that can meet the zero set,
    // as well as six fine-prior standard deviations and half a fine cell for rounding.
    const double band = (kWindowRadius + 0.5) * std::sqrt(3.) * h + 6. * sigma;
    for (int z = start[2]; z < std::min(start[2] + kStatsTile, stats[2]); ++z)
        for (int y = start[1]; y < std::min(start[1] + kStatsTile, stats[1]); ++y)
            for (int x = start[0]; x < std::min(start[0] + kStatsTile, stats[0]); ++x)
            {
                const Shape p{x, y, z};
                Shape center;
                StatisticsWindow window{index(stats, x, y, z)};
                for (int a = 0; a < 3; ++a)
                {
                    const int coarse = std::min(p[a] * kWindowStride, mean.n[a] - 1);
                    center[a] = int(std::lround(double(coarse) * (size[a] - 1) / (mean.n[a] - 1)));
                    window.lo[a] = std::max(center[a] - kWindowRadius, 0);
                    window.hi[a] = std::min(center[a] + kWindowRadius, size[a] - 1);
                }
                if (std::abs(fine.data[index(size, center[0], center[1], center[2])]) > band)
                {
                    sigmaWindows.data[window.index] = sigma;
                    ellWindows.data[window.index] = curves.front().ell;
                    continue;
                }
                windows.push_back(window);
                for (int a = 0; a < 3; ++a)
                {
                    lower[a] = std::min(lower[a], window.lo[a]);
                    upper[a] = std::max(upper[a], window.hi[a]);
                }
            }
    if (windows.empty())
        return;
    Shape cells, dims;
    for (int a = 0; a < 3; ++a)
    {
        cells[a] = upper[a] - lower[a];
        dims[a] = cells[a] + 1; // zero border planes for integral volumes
    }
    constexpr int terms = 11; // first moment, square, and 3 lags on each of the 3 axes
    std::vector<std::array<double, terms>> summed(volume(dims));
    std::vector<double> phase(volume(cells));
    const size_t delta[3] = {1, size_t(cells[0]), size_t(cells[0]) * cells[1]};
    const double gauss[] = {0.21132486540518711775, 0.78867513459481288225};
    std::array<std::array<std::vector<LinearSample>, 2>, 3> coarseBasis;
    for (int a = 0; a < 3; ++a)
        for (int s = 0; s < 2; ++s)
            for (int j = lower[a]; j < upper[a]; ++j)
                coarseBasis[a][s].push_back(sampleCoordinate((j + gauss[s]) * (mean.n[a] - 1) / (size[a] - 1), mean.n[a]));
    for (int pz = 0; pz < 2; ++pz)
        for (int py = 0; py < 2; ++py)
            for (int px = 0; px < 2; ++px)
            {
                for (int z = 0; z < cells[2]; ++z)
                    for (int y = 0; y < cells[1]; ++y)
                        for (int x = 0; x < cells[0]; ++x)
                        {
                            const double f =
                                sampleGrid(fine, {lower[0] + x, gauss[px]}, {lower[1] + y, gauss[py]}, {lower[2] + z, gauss[pz]});
                            const double c = sampleGrid(mean, coarseBasis[0][px][x], coarseBasis[1][py][y], coarseBasis[2][pz][z]);
                            phase[index(cells, x, y, z)] = f - c;
                        }
                for (int z = 0; z < cells[2]; ++z)
                    for (int y = 0; y < cells[1]; ++y)
                        for (int x = 0; x < cells[0]; ++x)
                        {
                            const Shape p{x, y, z};
                            const auto i = index(cells, x, y, z);
                            auto& v = summed[index(dims, x + 1, y + 1, z + 1)];
                            const double a = phase[i];
                            v[0] += a;
                            v[1] += a * a;
                            for (int r = 0; r < 3; ++r)
                                for (int axis = 0; axis < 3; ++axis)
                                    if (p[axis] + lags[r] < cells[axis])
                                        v[2 + 3 * r + axis] += a * phase[i + lags[r] * delta[axis]];
                        }
            }
    const size_t strides[3] = {1, size_t(dims[0]), size_t(dims[0]) * dims[1]};
    for (int a = 0; a < 3; ++a)
        for (int z = 1; z < dims[2]; ++z)
            for (int y = 1; y < dims[1]; ++y)
                for (int x = 1; x < dims[0]; ++x)
                {
                    const auto i = index(dims, x, y, z);
                    for (int k = 0; k < terms; ++k)
                        summed[i][k] += summed[i - strides[a]][k];
                }
    auto sum = [&](Shape lo, Shape hi, int term)
    {
        double result = 0.;
        for (int i = 0; i < 8; ++i)
        {
            int x = ((i & 1) ? lo[0] : hi[0]) - lower[0];
            int y = ((i & 2) ? lo[1] : hi[1]) - lower[1];
            int z = ((i & 4) ? lo[2] : hi[2]) - lower[2];
            const bool negative = ((i ^ (i >> 1) ^ (i >> 2)) & 1) != 0;
            result += (negative ? -1. : 1.) * summed[index(dims, x, y, z)][term];
        }
        return result;
    };
    auto count = [](Shape lo, Shape hi) { return size_t(8) * (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]); };
    for (const auto& w : windows)
    {
        WindowMoments moments;
        const double n = double(count(w.lo, w.hi));
        const double average = sum(w.lo, w.hi, 0) / n;
        moments.variance = std::max(0., sum(w.lo, w.hi, 1) / n - average * average);
        // Roundoff in the float mean projection has no identifiable correlation length.
        const double precision = 2. * std::numeric_limits<float>::epsilon() * band;
        if (moments.variance <= precision * precision)
            moments.variance = 0.;
        for (int r = 0; r < 3; ++r)
            for (int a = 0; a < 3; ++a)
            {
                if (w.hi[a] - w.lo[a] <= lags[r])
                    continue;
                Shape end = w.hi, begin = w.lo;
                end[a] -= lags[r];
                begin[a] += lags[r];
                const auto pairs = count(w.lo, end);
                moments.counts[r][a] = pairs;
                const double inv = 1. / double(pairs);
                moments.covariance[r][a] = inv * (sum(w.lo, end, 2 + 3 * r + a) - sum(w.lo, end, 0) * inv * sum(begin, w.hi, 0));
            }
        const auto fit = fitWindow(moments, curves.front(), sigma, curves);
        sigmaWindows.data[w.index] = fit[0];
        ellWindows.data[w.index] = fit[1];
    }
}

openvdb::FloatGrid::Ptr toVDB(Grid& input, const char* name, const openvdb::math::Transform::Ptr& transform, float background)
{
    const auto n = input.n;
    const openvdb::CoordBBox bbox(openvdb::Coord(0), openvdb::Coord(n[0]-1, n[1]-1, n[2]-1));
    // A sentinel makes all finite field values active, including exact surface zeros.
    auto grid = openvdb::FloatGrid::create(std::numeric_limits<float>::max());
    openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(bbox, input.data.data());
    openvdb::tools::copyFromDense(dense, *grid, 0.f);
    grid->tree().root().setBackground(background, true);
    grid->setTransform(transform);
    grid->setName(name);
    return grid;
}

struct FilteredLevel
{
    Grid mean, sigma, ell;
};

// At large reductions a window must extend into the coarse cell: every one of its
// corners can be in air while its interior contains several sheets. Accumulate
// eight phases of the original trilinear field, including fine features between
// coarse nodes. Reuse a single fine-cell buffer across phases rather than
// allocating an integral volume the size of a potentially asset-wide window.
void fitWideSurface(const Grid& fine, const Grid& mean, double ratio, double h, float sigma,
                    const std::vector<KernelCurve>& curves, Shape lags, Grid& amplitudes, Grid& lengths)
{
    const int radius = std::max(kWindowRadius, int(std::ceil(.75 * ratio)));
    const double band = (radius + .5) * std::sqrt(3.) * h + 6. * sigma;
    const double precision = 2. * std::numeric_limits<float>::epsilon() * band;
    const int fineCells = fine.n[0] - 1;
    const Shape cells{fineCells, fineCells, fineCells};
    std::vector<StatisticsWindow> windows;
    std::fill(amplitudes.data.begin(), amplitudes.data.end(), sigma);
    std::fill(lengths.data.begin(), lengths.data.end(), curves.front().ell);
    for (int z = 0; z < mean.n[2]; ++z)
        for (int y = 0; y < mean.n[1]; ++y)
            for (int x = 0; x < mean.n[0]; ++x)
            {
                const Shape center{int(std::lround(x * ratio)), int(std::lround(y * ratio)), int(std::lround(z * ratio))};
                if (std::abs(fine.data[index(fine.n, center[0], center[1], center[2])]) > band) continue;
                StatisticsWindow w{index(mean.n,x,y,z)};
                for (int axis = 0; axis < 3; ++axis)
                {
                    w.lo[axis] = std::max(0, center[axis] - radius);
                    w.hi[axis] = std::min(fineCells, center[axis] + radius);
                }
                windows.push_back(w);
            }
    if (windows.empty()) return;

    std::vector<float> phase(volume(cells));
    std::vector<detail::WindowSums> sums(windows.size());
    constexpr double gauss[] = {.21132486540518711775, .78867513459481288225};
    std::array<std::vector<LinearSample>, 2> basis;
    for (int s = 0; s < 2; ++s)
        for (int i = 0; i < fineCells; ++i)
            basis[s].push_back(sampleCoordinate((i + gauss[s]) / ratio, mean.n[0]));
    for (int pz = 0; pz < 2; ++pz)
        for (int py = 0; py < 2; ++py)
            for (int px = 0; px < 2; ++px)
            {
                tbb::parallel_for(size_t(0), size_t(fineCells)*fineCells, [&](size_t row)
                {
                    const int y = int(row % fineCells), z = int(row / fineCells);
                    const LinearSample fy{y,gauss[py]}, fz{z,gauss[pz]};
                    float* dst = phase.data() + row * fineCells;
                    for (int x = 0; x < fineCells; ++x)
                        dst[x] = float(sampleGrid(fine,{x,gauss[px]},fy,fz) -
                                       sampleGrid(mean,basis[px][x],basis[py][y],basis[pz][z]));
                });
                tbb::parallel_for(size_t(0), windows.size(), [&](size_t i)
                {
                    const auto& w = windows[i];
                    detail::accumulate(sums[i], phase.data(), cells, w.lo, w.hi, lags);
                });
            }
    for (size_t i = 0; i < windows.size(); ++i)
    {
        auto moments = sums[i].finish();
        if (moments.variance <= precision*precision) moments.variance = 0.;
        const auto fit = fitWindow(moments, curves.front(), sigma, curves);
        amplitudes.data[windows[i].index] = fit[0];
        lengths.data[windows[i].index] = fit[1];
    }
}

FilteredLevel fitLevel(Grid& fine, double h, float sigma, float ell, float spacing, float kernelRadiusInEll, bool surfaceBand,
                       int coarseResolution = 0)
{
    const Shape size = fine.n;
    const double ratio = coarseResolution ? double(size[0]-1)/(coarseResolution-1) : 2.;
    const bool wide = surfaceBand && ratio > 4.;
    const double minEll = std::min(double(ell), std::max(0.25 * ell, 0.5 * spacing));
    const double maxEll = std::max(2.0 * ell, (wide ? 2. * ratio : 8.) * h);
    const double diagonal = double(h) * std::hypot(double(size[0] - 1), double(size[1] - 1), double(size[2] - 1));
    FALCOR_CHECK(maxEll <= std::numeric_limits<float>::max() &&
                 (diagonal + maxEll * kernelRadiusInEll) / spacing < 8388608.0,
                 "Mountain GP flight or kernel support exceeds single-precision lattice coordinates.");
    Grid mean = projectAxis(projectAxis(projectAxis(fine, 0, coarseResolution), 1, coarseResolution), 2, coarseResolution);
    // Retain a short lag and also measure correlation over the scale of the unresolved geometry.
    const Shape lags = {1, std::max(2,int(std::lround(.25 * ratio))), std::max(4,int(std::lround(.5 * ratio)))};
    const KernelCurve prior = kernelCurve(ell, h, spacing, kernelRadiusInEll, lags);
    std::vector<KernelCurve> candidates{prior}; // Preserve the exact input model on ties.
    for (int i = 0; i <= 48; ++i)
        candidates.push_back(kernelCurve(float(minEll * std::pow(maxEll / minEll, i / 48.0)), h, spacing, kernelRadiusInEll, lags));
    if (wide)
    {
        Grid amplitudes(mean.n), lengths(mean.n);
        fitWideSurface(fine, mean, ratio, h, sigma, candidates, lags, amplitudes, lengths);
        std::vector<float>().swap(fine.data);
        FALCOR_CHECK(std::all_of(amplitudes.data.begin(), amplitudes.data.end(), [](float s) { return std::isfinite(s) && s >= 0.f; }),
                     "Fitted mesh GP amplitudes exceed the representable range.");
        return {std::move(mean), std::move(amplitudes), std::move(lengths)};
    }
    Shape statsShape;
    for (int a = 0; a < 3; ++a) statsShape[a] = (mean.n[a] - 2) / kWindowStride + 2;
    Grid sigmaWindows(statsShape), ellWindows(statsShape);
    if (surfaceBand)
    {
        Shape tiles;
        for (int a = 0; a < 3; ++a) tiles[a] = (statsShape[a] + kStatsTile - 1) / kStatsTile;
        tbb::parallel_for(size_t(0), volume(tiles), [&](size_t j)
        {
            Shape start{int(j % tiles[0]) * kStatsTile, int(j / tiles[0] % tiles[1]) * kStatsTile,
                        int(j / (size_t(tiles[0]) * tiles[1])) * kStatsTile};
            fitSurfaceTile(fine, mean, start, h, sigma, candidates, lags, sigmaWindows, ellWindows);
        });
    }
    else
    {
        // The dense workspace is reused for the residual after the immutable L0 is saved.
        tbb::parallel_for(size_t(0), size_t(size[1]) * size[2], [&](size_t row)
        {
            int y = int(row % size[1]), z = int(row / size[1]);
            for (int x = 0; x < size[0]; ++x)
                fine.data[row * size[0] + x] -= interpolate(mean, {x,y,z}, size, 2);
        });

        tbb::parallel_for(size_t(0), sigmaWindows.data.size(), [&](size_t j)
        {
            Shape p = {int(j % statsShape[0]), int(j / statsShape[0] % statsShape[1]), int(j / (size_t(statsShape[0]) * statsShape[1]))};
            Shape lo, hi;
            for (int a = 0; a < 3; ++a)
            {
                int center = 2 * std::min(p[a] * kWindowStride, mean.n[a] - 1);
                lo[a] = std::max(0, center - kWindowRadius);
                hi[a] = std::min(size[a], center + kWindowRadius + 1);
            }
            const auto fit = fitWindow(continuousWindowMoments(fine.data.data(), size, lo, hi, lags), prior, sigma, candidates);
            sigmaWindows.data[j] = fit[0];
            ellWindows.data[j] = fit[1];
        });
    }
    std::vector<float>().swap(fine.data);
    Grid amplitudes(mean.n), lengths(mean.n);
    tbb::parallel_for(size_t(0), size_t(mean.n[1]) * mean.n[2], [&](size_t row)
    {
        int y = int(row % mean.n[1]), z = int(row / mean.n[1]);
        for (int x = 0; x < mean.n[0]; ++x)
        {
            size_t i = row * mean.n[0] + x;
            amplitudes.data[i] = interpolate(sigmaWindows, {x,y,z}, mean.n, kWindowStride);
            lengths.data[i] = interpolate(ellWindows, {x,y,z}, mean.n, kWindowStride);
        }
    });
    FALCOR_CHECK(std::all_of(amplitudes.data.begin(), amplitudes.data.end(), [](float s) { return std::isfinite(s) && s >= 0.f; }),
                 "Fitted mountain GP amplitudes exceed the representable range.");
    return {std::move(mean), std::move(amplitudes), std::move(lengths)};
}

} // namespace

void bake(const std::filesystem::path& meshPath, const std::filesystem::path& output, float h, float sigma, float ell,
          float latticeSpacingInEll, float kernelRadiusInEll)
{
    const float spacing = ell * latticeSpacingInEll;
    FALCOR_CHECK(std::isfinite(h) && h > 0 && std::isfinite(ell) && ell > 0 && std::isfinite(sigma) && sigma >= 0 &&
                 std::isfinite(spacing) && spacing > 0 && std::isfinite(kernelRadiusInEll) && kernelRadiusInEll > latticeSpacingInEll,
                 "Invalid mountain GP spacing, amplitude, correlation length or kernel radius.");
    FALCOR_CHECK(!output.empty() && (!std::filesystem::exists(output) || !std::filesystem::equivalent(meshPath, output)),
                 "The mountain bake needs an output path separate from the input mesh.");
    MeshDistanceField mesh(meshPath);
    const auto box = mesh.getBounds();
    const float pad = std::max(6.f * sigma, 4.f * h);
    const float3 origin = box.minPoint - float3(pad);
    Shape size;
    for (int a = 0; a < 3; ++a)
    {
        const double coarseCells = std::ceil((double(box.maxPoint[a]) + pad - origin[a]) / (2.0 * h));
        FALCOR_CHECK(coarseCells >= 1 && coarseCells < (INT32_MAX - 1) / 2 &&
                     origin[a] + h > origin[a] && box.maxPoint[a] + h > box.maxPoint[a],
                     "Mountain grid exceeds representable coordinates; increase the voxel size or recenter the mesh.");
        size[a] = 2 * int(coarseCells) + 1;
    }
    Grid fine(size);
    tbb::parallel_for(size_t(0), size_t(size[1]) * size[2], [&](size_t row)
    {
        int y = int(row % size[1]), z = int(row / size[1]);
        mesh.sampleRow(float3(origin.x, origin.y + y * h, origin.z + z * h), h, size[0], fine.data.data() + row * size[0]);
    });
    openvdb::initialize();
    auto fineTransform = openvdb::math::Transform::createLinearTransform(h);
    fineTransform->postTranslate(openvdb::Vec3d(origin.x, origin.y, origin.z));
    auto coarseTransform = fineTransform->copy();
    coarseTransform->preScale(2.);
    auto fineVDB = toVDB(fine, "mean_L0", fineTransform, pad);
    auto filtered = fitLevel(fine, h, sigma, ell, spacing, kernelRadiusInEll, false);
    const auto extremes = std::minmax_element(filtered.ell.data.begin(), filtered.ell.data.end());
    fineVDB->insertMeta("mountain.version", openvdb::Int32Metadata(1));
    fineVDB->insertMeta("mountain.fitVersion", openvdb::Int32Metadata(3));
    fineVDB->insertMeta("mountain.latticeSpacingInEll", openvdb::FloatMetadata(latticeSpacingInEll));
    fineVDB->insertMeta("mountain.sigma", openvdb::FloatMetadata(sigma));
    fineVDB->insertMeta("mountain.ell", openvdb::FloatMetadata(ell));
    fineVDB->insertMeta("mountain.latticeSpacing", openvdb::FloatMetadata(latticeSpacingInEll * std::min(ell, *extremes.first)));
    fineVDB->insertMeta("mountain.kernelRadiusInEll", openvdb::FloatMetadata(kernelRadiusInEll));
    fineVDB->insertMeta("mountain.minEll", openvdb::FloatMetadata(std::min(ell, *extremes.first)));
    fineVDB->insertMeta("mountain.maxEll", openvdb::FloatMetadata(std::max(ell, *extremes.second)));
    GPIS::writeVDBAsset(output, {fineVDB, toVDB(filtered.mean, "mean_L1", coarseTransform, pad),
                        toVDB(filtered.sigma, "sigma_L1", coarseTransform, sigma),
                        toVDB(filtered.ell, "ell_L1", coarseTransform, ell)});
}
}

namespace MeshGPISLOD
{
Result fit(const openvdb::FloatGrid& fine, float fineSigma, float fineEll, float latticeSpacingInEll,
           float kernelRadiusInEll, int coarseResolution)
{
    const auto box = fine.evalActiveVoxelBoundingBox();
    const int n = box.dim().x();
    FALCOR_CHECK(
        n >= 2 && box.min() == openvdb::Coord(0) && box.dim() == openvdb::Coord(n),
        "Mesh GP filtering requires cubic SDF nodes starting at index zero."
    );
    FALCOR_CHECK(coarseResolution == 0 || (coarseResolution >= 2 && coarseResolution < n),
                 "Coarse GP resolution must be between 2 and N-1 nodes per axis.");
    const int coarse = coarseResolution ? coarseResolution : n / 2 + 1;
    const double fineSpacing = fine.voxelSize().x();
    const float latticeSpacing = fineEll * latticeSpacingInEll;
    FALCOR_CHECK(
        fine.transform().isLinear() && fine.hasUniformVoxels() && std::isfinite(fineSpacing) && fineSpacing > 0. &&
            std::isfinite(fineSigma) && fineSigma >= 0.f && std::isfinite(fineEll) && fineEll > 0.f && std::isfinite(latticeSpacing) &&
            latticeSpacing > 0.f && std::isfinite(kernelRadiusInEll) && kernelRadiusInEll > latticeSpacingInEll,
        "Invalid mesh GP geometry or kernel parameters."
    );
    FALCOR_CHECK(fine.activeVoxelCount() == MountainGPIS::volume({n, n, n}), "Expected a full-domain fine SDF.");
    MountainGPIS::Grid source({n, n, n});
    openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(box, source.data.data());
    openvdb::tools::copyToDense(fine, dense);
    FALCOR_CHECK(
        std::all_of(source.data.begin(), source.data.end(), [](float v) { return std::isfinite(v); }), "Non-finite value in fine SDF."
    );
    auto level = MountainGPIS::fitLevel(source, fineSpacing, fineSigma, fineEll, latticeSpacing, kernelRadiusInEll, true, coarse);
    auto transform = fine.transform().copy();
    transform->preScale(double(n - 1) / (coarse - 1));
    return {
        MountainGPIS::toVDB(level.mean, "mean_L1", transform, fine.background()),
        MountainGPIS::toVDB(level.sigma, "sigma_L1", transform, fineSigma),
        MountainGPIS::toVDB(level.ell, "ell_L1", transform, fineEll)};
}
} // namespace MeshGPISLOD
