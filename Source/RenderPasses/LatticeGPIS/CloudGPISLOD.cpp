#include "CloudGPISLOD.h"
#include "CloudTransmissionFit.h"
#include "Core/Error.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <tbb/parallel_for.h>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/tools/Dense.h>
#include <openvdb/tools/Interpolation.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace CloudGPISLOD
{
namespace
{
using V3 = openvdb::Vec3d;
using M3 = openvdb::math::Mat3<double>;
using Coord = openvdb::Coord;
using Transform = openvdb::math::Transform;
using Grid = openvdb::FloatGrid;
constexpr double kVacuumTarget = 1.4867199409049055e-6; // phi(5) / Phi(5)

size_t index(int x, int y, int z, int n) { return x + size_t(n) * (y + size_t(n) * z); }

Grid::Ptr grid(std::vector<float>& data, int n, const Transform::Ptr& transform, const char* name)
{
    // Activate even the constant exterior so all native levels have identical bounds.
    auto result = Grid::create(std::numeric_limits<float>::max());
    openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(
        openvdb::CoordBBox(Coord(0), Coord(n - 1)), data.data());
    openvdb::tools::copyFromDense(dense, *result, 0.f);
    result->tree().root().setBackground(0.f, true);
    result->setTransform(transform);
    result->setName(name);
    return result;
}

// Exact weights for the integral of the fine piecewise-linear interpolant
// over a coarse node's box, clipped at the domain boundary. The tensor product
// handles non-integer ratios such as 511/63 without dropping partial cells.
struct Weight { int i; double w; };
using Window = std::vector<Weight>;
std::vector<Window> boxWeights(int n, int k)
{
    const double ratio = double(n - 1) / (k - 1);
    std::vector<Window> windows(k);
    for (int i = 0; i < k; ++i)
    {
        const double lo = std::max(0., (i - .5) * ratio), hi = std::min(double(n - 1), (i + .5) * ratio);
        auto& w = windows[i];
        w.push_back({int(lo), 0.});
        for (int j = int(lo); j < hi; ++j)
        {
            const double a = std::max(0., lo - j), b = std::min(1., hi - j), mass = (b - a) / (hi - lo);
            w.back().w += mass * (1. - .5 * (a + b));
            w.push_back({j + 1, mass * .5 * (a + b)});
        }
    }
    return windows;
}

M3 outer(const V3& v) { return M3(v * v.x(), v * v.y(), v * v.z()); }

struct Moments
{
    double mass = 0., sum = 0., square = 0., gradMass = 0.;
    V3 gradSum{0.};
    M3 gradSquare = M3::zero();

    // Match the value and negative Hessian of the local covariance at zero lag.
    // For the squared exponential kernel these moments are sigma^2 and sigma^2 P.
    M3 fit(const Options& o, float& sigma, float& ell, float& shortest) const
    {
        const double prior = double(o.sigma) * o.sigma;
        const double scale = 1. / (double(o.ell) * o.ell);
        const double variance = prior + (mass > 0. ? std::max(0., (square - sum * sum / mass) / mass) : 0.);
        sigma = float(std::sqrt(variance));
        M3 hessian = M3::identity() * (prior * scale);
        if (gradMass > 0.)
            hessian += gradSquare * (1. / gradMass) - outer(gradSum / gradMass);
        const double trace = hessian(0, 0) + hessian(1, 1) + hessian(2, 2);
        M3 frame;
        V3 eigen;
        FALCOR_CHECK(openvdb::math::diagonalizeSymmetricMatrix(hessian * (1. / trace), frame, eigen),
                     "Could not diagonalize the cloud residual gradient covariance.");
        // Limit principal lengths to [ell_f / 2, 2 ell_f] for the common noise lattice.
        M3 precision = M3::zero();
        double total = 0.;
        for (int i = 0; i < 3; ++i)
        {
            const double p = std::clamp(eigen[i] * trace / variance, scale / (kMaxLengthRatio * kMaxLengthRatio),
                                        scale / (kMinLengthRatio * kMinLengthRatio));
            precision += outer(frame.col(i)) * p;
            total += p;
            shortest = std::min(shortest, float(1. / std::sqrt(p)));
        }
        ell = float(std::sqrt(3. / total)); // Isotropic projection with the same trace.
        return precision;
    }
};

// Evaluate residuals at fine nodes. Using the interpolated coarse mean, not the
// nearest coarse node, removes resolved gradients before estimating detail.
double residual(const std::vector<float>& fine, const std::vector<float>& average, int n, int k, int x, int y, int z)
{
    const V3 p = V3(x, y, z) * (double(k - 1) / (n - 1));
    const int i = std::min(int(p.x()), k - 2), j = std::min(int(p.y()), k - 2), l = std::min(int(p.z()), k - 2);
    const V3 f = p - V3(i, j, l);
    const float* a = &average[index(i, j, l, k)];
    auto line = [&](size_t b) { return a[b] * (1. - f.x()) + a[b + 1] * f.x(); };
    auto plane = [&](size_t b) { return line(b) * (1. - f.y()) + line(b + k) * f.y(); };
    return fine[index(x, y, z, n)] - (plane(0) * (1. - f.z()) + plane(size_t(k) * k) * f.z());
}
} // namespace

Result fit(const Grid& density, const Options& o)
{
    const int n = o.fineResolution, k = o.coarseResolution;
    FALCOR_CHECK(o.transmissionSamples == 0 || (o.transmissionSamples >= 2 && o.transmissionSamples % 2 == 0),
                 "Transmission calibration requires pairs of antithetic samples or zero to disable.");
    FALCOR_CHECK(k >= 2 && n > k && double(n) * n * n <= INT32_MAX, "Expected 2 <= coarse < fine and at most INT32_MAX nodes.");
    FALCOR_CHECK(std::isfinite(o.sigma) && o.sigma > 0.f && std::isfinite(5.f * o.sigma) &&
                 o.ell > 0.f && std::isfinite(2.f * o.ell) && std::isfinite(4.f / o.ell / o.ell) &&
                 .25f / o.ell / o.ell > 0.f && std::isfinite(o.extinctionScale) && o.extinctionScale >= 0.f,
                 "Invalid cloud amplitude, correlation length or extinction scale.");
    FALCOR_CHECK(density.transform().isLinear(), "Expected an affine cloud density transform.");
    auto source = density.deepCopy(); // validateDensity activates nonzero inactive tiles.
    const float maximum = GPISDensity::validateDensity(*source);
    FALCOR_CHECK(maximum > 0.f, "Input cloud has no density from which to determine its bounds.");
    const double factor = GPISDensity::kSqrtTwoPi * o.extinctionScale;
    const double maxTarget = 2. * factor * o.ell * maximum;
    FALCOR_CHECK(maxTarget <= std::numeric_limits<float>::max() && maxTarget * o.sigma < std::numeric_limits<float>::max(),
                 "Cloud extinction exceeds the representable range.");

    Result result;
    const auto domain = source->evalActiveVoxelBoundingBox();
    result.densityBounds = GPISDensity::transformBox(source->transform(), domain.min().asVec3d() - V3(1.), domain.max().asVec3d() + V3(1.));
    const auto extent = result.densityBounds.extent(), center = result.densityBounds.center();
    const double side = std::max({extent.x, extent.y, extent.z});
    FALCOR_CHECK(side > 0. && std::isfinite(side) && all(isfinite(center)), "Invalid cloud domain.");
    const double h = side / (n - 1);
    const V3 origin = V3(center.x, center.y, center.z) - V3(.5 * side);
    auto fineTransform = Transform::createLinearTransform(h);
    auto coarseTransform = Transform::createLinearTransform(side / (k - 1));
    fineTransform->postTranslate(origin);
    coarseTransform->postTranslate(origin);
    const float vacuum = 5.f * o.sigma;
    auto mean = [&](double rho, float sigma, float ell)
    {
        const double target = factor * ell * rho;
        return target <= kVacuumTarget ? vacuum : sigma * GPISDensity::normalizedMean(target);
    };

    // A and B sample the same continuous source. Keep A in density units until
    // C has been integrated, since the extinction-to-mean map is nonlinear.
    std::vector<float> fine(size_t(n) * n * n);
    const size_t count = size_t(k) * k * k;
    std::vector<float> point(count), average(count), rho(count);
    auto sample = [&](std::vector<float>& dst, int size)
    {
        const double step = side / (size - 1);
        const auto& bounds = result.densityBounds;
        tbb::parallel_for(0, size, [&](int z)
        {
            openvdb::tree::ValueAccessor<const openvdb::FloatTree, false> access(source->constTree());
            for (int y = 0; y < size; ++y)
            {
                const V3 row = origin + V3(0., y * step, z * step);
                if (row.y() < bounds.minPoint.y || row.y() > bounds.maxPoint.y ||
                    row.z() < bounds.minPoint.z || row.z() > bounds.maxPoint.z) continue;
                for (int x = 0; x < size; ++x)
                {
                    const V3 p = source->worldToIndex(row + V3(x * step, 0., 0.));
                    dst[index(x, y, z, size)] = std::clamp(openvdb::tools::BoxSampler::sample(access, p), 0.f, maximum);
                }
            }
        });
    };
    sample(fine, n);
    sample(point, k);
    const auto windows = boxWeights(n, k);
    tbb::parallel_for(0, k, [&](int z)
    {
        for (int y = 0; y < k; ++y)
            for (int x = 0; x < k; ++x)
            {
                double sum = 0.;
                for (auto c : windows[z])
                    for (auto b : windows[y])
                        for (auto a : windows[x])
                            sum += a.w * b.w * c.w * fine[index(a.i, b.i, c.i, n)];
                const size_t id = index(x, y, z, k);
                rho[id] = float(sum);
                point[id] = mean(point[id], o.sigma, o.ell);
                average[id] = mean(rho[id], o.sigma, o.ell);
            }
    });
    tbb::parallel_for(0, n, [&](int z)
    {
        for (size_t i = index(0, 0, z, n); i < index(0, 0, z + 1, n); ++i)
            fine[i] = mean(fine[i], o.sigma, o.ell);
    });

    std::vector<float> mu(count, vacuum), sigma(count, 0.f), ell(count, o.ell);
    std::vector<float> shortestBySlice(k, o.ell);
    const double priorPrecision = 1. / (double(o.ell) * o.ell);
    std::vector<openvdb::Vec3s> diag(count, openvdb::Vec3s(float(priorPrecision))), off(count, openvdb::Vec3s(0.f));
    tbb::parallel_for(0, k, [&](int z)
    {
        for (int y = 0; y < k; ++y)
            for (int x = 0; x < k; ++x)
            {
                const size_t id = index(x, y, z, k);
                if (average[id] >= vacuum) continue;
                Moments m;
                auto r = [&](int i, int j, int l) { return residual(fine, average, n, k, i, j, l); };
                for (auto c : windows[z])
                    for (auto b : windows[y])
                        for (auto a : windows[x])
                        {
                            const int i = a.i, j = b.i, l = c.i;
                            const size_t s = index(i, j, l, n);
                            // Vacuum is a mask, not a measurement of the random field.
                            if (fine[s] >= vacuum) continue;
                            const double w = a.w * b.w * c.w, v = r(i, j, l);
                            m.mass += w;
                            m.sum += w * v;
                            m.square += w * v * v;
                            if (i == 0 || j == 0 || l == 0 || i == n-1 || j == n-1 || l == n-1 ||
                                fine[s-1] >= vacuum || fine[s+1] >= vacuum || fine[s-n] >= vacuum || fine[s+n] >= vacuum ||
                                fine[s-n*n] >= vacuum || fine[s+n*n] >= vacuum) continue;
                            const V3 grad = V3(r(i+1,j,l) - r(i-1,j,l), r(i,j+1,l) - r(i,j-1,l),
                                               r(i,j,l+1) - r(i,j,l-1)) / (2. * h);
                            m.gradMass += w;
                            m.gradSum += grad * w;
                            m.gradSquare += outer(grad) * w;
                        }
                const M3 precision = m.fit(o, sigma[id], ell[id], shortestBySlice[z]);
                // Preserve the coarse extinction under the new isotropic prior.
                // D and E share this mean so only the directional projection changes.
                mu[id] = mean(rho[id], sigma[id], ell[id]);
                if (factor * ell[id] * rho[id] <= kVacuumTarget) sigma[id] = 0.f;
                diag[id] = openvdb::Vec3s(float(precision(0, 0)), float(precision(1, 1)), float(precision(2, 2)));
                off[id] = openvdb::Vec3s(float(precision(0, 1)), float(precision(0, 2)), float(precision(1, 2)));
            }
    });
    result.fine = grid(fine, n, fineTransform, "mean_L0");
    result.point = grid(point, k, coarseTransform, "point_L1");
    result.average = grid(average, k, coarseTransform, "average_L1");
    result.mean = grid(mu, k, coarseTransform, "mean_L1");
    result.sigma = grid(sigma, k, coarseTransform, "sigma_L1");
    result.ell = grid(ell, k, coarseTransform, "ell_L1");
    auto vectorGrid = [&](const char* name, const std::vector<openvdb::Vec3s>& values)
    {
        auto out = openvdb::Vec3SGrid::create();
        out->setName(name);
        out->setTransform(coarseTransform);
        auto access = out->getAccessor();
        for (int z = 0; z < k; ++z)
            for (int y = 0; y < k; ++y)
                for (int x = 0; x < k; ++x)
                    access.setValue(Coord(x, y, z), values[index(x, y, z, k)]);
        return out;
    };
    result.precisionDiag = vectorGrid("precision_diag_L1", diag);
    result.precisionOff = vectorGrid("precision_off_L1", off);
    result.mean->insertMeta("gpis.spatialVersion", openvdb::Int32Metadata(1));
    result.fine->insertMeta("cloud.version", openvdb::Int32Metadata(1));
    auto put = [&](const char* name, float v) { result.fine->insertMeta(name, openvdb::FloatMetadata(v)); };
    put("cloud.sigma", o.sigma);
    put("cloud.ell", o.ell);
    put("cloud.extinctionScale", o.extinctionScale);
    const float minEll = *std::min_element(shortestBySlice.begin(), shortestBySlice.end());
    put("cloud.latticeSpacing", .5f * minEll);
    put("cloud.kernelRadiusInEll", 3.f);
    put("cloud.minEll", minEll);
    put("cloud.maxEll", kMaxLengthRatio * o.ell);
    if (o.transmissionSamples > 0) fitTransmission(result, o);
    return result;
}
} // namespace CloudGPISLOD
