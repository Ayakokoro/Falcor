#include "MountainGPISBake.h"
#include "MountainGPISFit.h"
#include "MeshDistanceField.h"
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

// The trilinear design matrix is a tensor product. Apply the three 1D least-squares
// projections in turn to get the minimizer over *all* fine nodes, including boundaries.
Grid projectAxis(const Grid& input, int axis)
{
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

openvdb::FloatGrid::Ptr toVDB(Grid& input, const char* name, float3 origin, double h, float background)
{
    const auto n = input.n;
    const openvdb::CoordBBox bbox(openvdb::Coord(0), openvdb::Coord(n[0]-1, n[1]-1, n[2]-1));
    // A sentinel makes all finite field values active, including exact surface zeros.
    auto grid = openvdb::FloatGrid::create(std::numeric_limits<float>::max());
    openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(bbox, input.data.data());
    openvdb::tools::copyFromDense(dense, *grid, 0.f);
    grid->tree().root().setBackground(background, true);
    auto transform = openvdb::math::Transform::createLinearTransform(h);
    transform->postTranslate(openvdb::Vec3d(origin.x, origin.y, origin.z));
    grid->setTransform(transform);
    grid->setName(name);
    return grid;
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
    const double minEll = std::min(double(ell), std::max(0.25 * ell, 0.5 * spacing));
    const double maxEll = std::max(2.0 * ell, 8.0 * h);
    const double diagonal = double(h) * std::hypot(double(size[0] - 1), double(size[1] - 1), double(size[2] - 1));
    FALCOR_CHECK(maxEll <= std::numeric_limits<float>::max() &&
                 (diagonal + maxEll * kernelRadiusInEll) / spacing < 8388608.0,
                 "Mountain GP flight or kernel support exceeds single-precision lattice coordinates.");
    Grid fine(size);
    tbb::parallel_for(size_t(0), size_t(size[1]) * size[2], [&](size_t row)
    {
        int y = int(row % size[1]), z = int(row / size[1]);
        mesh.sampleRow(float3(origin.x, origin.y + y * h, origin.z + z * h), h, size[0], fine.data.data() + row * size[0]);
    });
    openvdb::initialize();
    auto fineVDB = toVDB(fine, "mean_L0", origin, h, pad);
    Grid mean = projectAxis(projectAxis(projectAxis(fine, 0), 1), 2);
    // The dense workspace is reused for the residual after the immutable L0 is saved.
    tbb::parallel_for(size_t(0), size_t(size[1]) * size[2], [&](size_t row)
    {
        int y = int(row % size[1]), z = int(row / size[1]);
        for (int x = 0; x < size[0]; ++x)
            fine.data[row * size[0] + x] -= interpolate(mean, {x,y,z}, size, 2);
    });

    const Shape lags = {1, 2, 4}; // Fine-node lags along each world axis.
    const KernelCurve prior = kernelCurve(ell, h, spacing, kernelRadiusInEll, lags);
    std::vector<KernelCurve> candidates{prior}; // Preserve the exact input model on ties.
    for (int i = 0; i <= 48; ++i)
        candidates.push_back(kernelCurve(float(minEll * std::pow(maxEll / minEll, i / 48.0)), h, spacing, kernelRadiusInEll, lags));
    constexpr int windowStride = 2; // Coarse cells between parameter fits.
    constexpr int radius = 6;       // Fine cells on either side: adjacent windows overlap.
    Shape statsShape;
    for (int a = 0; a < 3; ++a) statsShape[a] = (mean.n[a] - 2) / windowStride + 2;
    Grid sigmaWindows(statsShape), ellWindows(statsShape);
    tbb::parallel_for(size_t(0), sigmaWindows.data.size(), [&](size_t j)
    {
        Shape p = {int(j % statsShape[0]), int(j / statsShape[0] % statsShape[1]), int(j / (size_t(statsShape[0]) * statsShape[1]))};
        Shape lo, hi;
        for (int a = 0; a < 3; ++a)
        {
            int center = 2 * std::min(p[a] * windowStride, mean.n[a] - 1);
            lo[a] = std::max(0, center - radius);
            hi[a] = std::min(size[a], center + radius + 1);
        }
        const auto fit = fitWindow(continuousWindowMoments(fine.data.data(), size, lo, hi, lags), prior, sigma, candidates);
        sigmaWindows.data[j] = fit[0];
        ellWindows.data[j] = fit[1];
    });
    std::vector<float>().swap(fine.data);
    Grid amplitudes(mean.n), lengths(mean.n);
    tbb::parallel_for(size_t(0), size_t(mean.n[1]) * mean.n[2], [&](size_t row)
    {
        int y = int(row % mean.n[1]), z = int(row / mean.n[1]);
        for (int x = 0; x < mean.n[0]; ++x)
        {
            size_t i = row * mean.n[0] + x;
            amplitudes.data[i] = interpolate(sigmaWindows, {x,y,z}, mean.n, windowStride);
            lengths.data[i] = interpolate(ellWindows, {x,y,z}, mean.n, windowStride);
        }
    });
    const auto extremes = std::minmax_element(lengths.data.begin(), lengths.data.end());
    FALCOR_CHECK(std::all_of(amplitudes.data.begin(), amplitudes.data.end(), [](float s) { return std::isfinite(s) && s >= 0.f; }),
                 "Fitted mountain GP amplitudes exceed the representable range.");
    fineVDB->insertMeta("mountain.version", openvdb::Int32Metadata(1));
    fineVDB->insertMeta("mountain.fitVersion", openvdb::Int32Metadata(3));
    fineVDB->insertMeta("mountain.sigma", openvdb::FloatMetadata(sigma));
    fineVDB->insertMeta("mountain.ell", openvdb::FloatMetadata(ell));
    fineVDB->insertMeta("mountain.latticeSpacing", openvdb::FloatMetadata(spacing));
    fineVDB->insertMeta("mountain.kernelRadiusInEll", openvdb::FloatMetadata(kernelRadiusInEll));
    fineVDB->insertMeta("mountain.minEll", openvdb::FloatMetadata(std::min(ell, *extremes.first)));
    fineVDB->insertMeta("mountain.maxEll", openvdb::FloatMetadata(std::max(ell, *extremes.second)));
    GPIS::writeVDBAsset(output, {fineVDB, toVDB(mean, "mean_L1", origin, 2.0*h, pad), toVDB(amplitudes, "sigma_L1", origin, 2.0*h, sigma),
                        toVDB(lengths, "ell_L1", origin, 2.0*h, ell)});
}
}
