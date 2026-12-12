#include "MeshSpatialFit.h"
#include "MeshMaterialBake.h"
#include "Core/Error.h"
#include <algorithm>
#include <cmath>
#include <tbb/parallel_for.h>
#include <vector>

namespace MeshSpatial
{
namespace
{
using V3 = openvdb::Vec3d;
using M3 = openvdb::math::Mat3<double>;
using Coord = openvdb::Coord;
using Access = openvdb::FloatGrid::ConstAccessor;

M3 outer(const V3& v) { return M3(v * v.x(), v * v.y(), v * v.z()); }

// Use the derivatives of the same trilinear interpolants as the renderer. No normal normalization.
struct Cell
{
    double f[8];

    Cell(const Access& values, const Coord& p)
    {
        for (int k = 0; k < 8; ++k)
            f[k] = values.getValue(p.offsetBy(k & 1, (k >> 1) & 1, k >> 2));
    }

    V3 gradient(const V3& p) const
    {
        auto lerp = [](double a, double b, double t) { return a + t * (b - a); };
        const double a = lerp(f[0], f[1], p.x()), b = lerp(f[2], f[3], p.x());
        const double c = lerp(f[4], f[5], p.x()), d = lerp(f[6], f[7], p.x());
        const double dx0 = lerp(f[1] - f[0], f[3] - f[2], p.y());
        const double dx1 = lerp(f[5] - f[4], f[7] - f[6], p.y());
        return V3(lerp(dx0, dx1, p.z()), lerp(b - a, d - c, p.z()), lerp(c - a, d - b, p.y()));
    }
};

struct Moments
{
    M3 second = M3::zero();
    V3 first = V3(0.);
    int count = 0;
};

// Estimate the covariance Hessian from gradient outer products, retaining xy, xz and yz.
// Use all adjacent cell observations at a node to avoid zero variance within a linear segment.
Moments sampleCell(const Access& src, const Access& dst, const Coord& cell, double ratio, double h, int samples)
{
    const Cell mean(dst, cell);
    Moments result;
    for (int z = 0; z < samples; ++z)
        for (int y = 0; y < samples; ++y)
            for (int x = 0; x < samples; ++x)
            {
                V3 offset = V3(x + .5, y + .5, z + .5) / double(samples);
                V3 p = (cell.asVec3d() + offset) * ratio;
                // At an exact fine knot either adjacent cell supplies a different one-sided gradient.
                // Move tied quadrature points in mirrored pairs so reflecting an asset preserves the fit.
                for (int a = 0; a < 3; ++a)
                    if (std::abs(p[a] - std::round(p[a])) < 1.e-9)
                    {
                        const double shift = std::min(.25, .25 * ratio / samples) * (offset[a] < .5 ? -1. : 1.);
                        p[a] += shift;
                        offset[a] += shift / ratio;
                    }
                const Coord low = Coord::floor(p);
                const V3 g = (Cell(src, low).gradient(p - low.asVec3d()) * ratio - mean.gradient(offset)) / h;
                result.first += g;
                result.second += outer(g);
                ++result.count;
            }
    return result;
}

void includeLength(Fit& fit, double length)
{
    fit.minEll = std::min(fit.minEll, float(length));
    fit.maxEll = std::max(fit.maxEll, float(length));
}

Fit makeFit(const openvdb::FloatGrid& mean, float fineEll)
{
    Fit result;
    result.minEll = result.maxEll = fineEll;
    result.precisionDiag = openvdb::Vec3SGrid::create(openvdb::Vec3s(float(1. / (double(fineEll) * fineEll))));
    result.precisionOff = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.f));
    result.precisionDiag->setName("precision_diag_L1");
    result.precisionOff->setName("precision_off_L1");
    result.precisionDiag->setTransform(mean.transform().copy());
    result.precisionOff->setTransform(mean.transform().copy());
    return result;
}

M3 fitPrecision(const Moments& m, double ell, double fineEll, double priorDerivativeVariance, Fit& fit)
{
    includeLength(fit, ell);
    const double baseline = 1. / (ell * ell);
    const M3 isotropic = M3::identity() * baseline;
    if (!m.count) return isotropic;

    // For k(r) = sigma^2 exp(-r^T Q r / 2), Cov(grad G) = sigma^2 Q. Independent
    // fine GP and residual contributions add. The scalar ACF fit supplies the overall scale.
    const M3 covariance = m.second * (1. / m.count) - outer(m.first / double(m.count));
    const double avg = (covariance(0, 0) + covariance(1, 1) + covariance(2, 2)) / 3.;
    if (avg <= 1.e-12) return isotropic;
    M3 frame;
    V3 eigen;
    FALCOR_CHECK(openvdb::math::diagonalizeSymmetricMatrix(covariance * (1. / avg), frame, eigen),
                 "Could not diagonalize the spatial GP residual covariance.");

    // Shrink poorly observed directions towards isotropy. Preserve the geometric mean
    // of the fitted lengths by centering their logarithms and limiting the whole shape together.
    V3 logShape;
    for (int i = 0; i < 3; ++i)
        logShape[i] = std::log(std::max(0., eigen[i]) + .1 + priorDerivativeVariance / avg);
    logShape -= V3((logShape.x() + logShape.y() + logShape.z()) / 3.);
    const double maxLog = std::max({logShape.x(), logShape.y(), logShape.z()});
    const double minLog = std::min({logShape.x(), logShape.y(), logShape.z()});
    if (maxLog - minLog < .02) return isotropic;
    // Principal lengths stay within [ell / 2, 2 ell] and at least half a noise lattice spacing.
    const double upper = std::max(0., 2. * std::log(std::min(2., 4. * ell / fineEll)));
    const double scale = std::min({1., upper / maxLog, -std::log(4.) / minLog});
    M3 precision = M3::zero();
    for (int i = 0; i < 3; ++i)
    {
        const double q = baseline * std::exp(logShape[i] * scale);
        precision += outer(frame.col(i)) * q;
        includeLength(fit, 1. / std::sqrt(q));
    }
    return precision;
}
} // namespace

Fit fit(const openvdb::FloatGrid& fine, const MeshGPISLOD::Result& coarse, float fineSigma, float fineEll)
{
    FALCOR_CHECK(coarse.mean && coarse.sigma && coarse.ell && std::isfinite(fineSigma) && fineSigma >= 0.f &&
                 std::isfinite(fineEll) && fineEll > 0.f, "Invalid spatial GP fit inputs.");
    const auto box = coarse.mean->evalActiveVoxelBoundingBox();
    const int cells = box.max().x();
    const int fineCells = fine.evalActiveVoxelBoundingBox().max().x();
    FALCOR_CHECK(cells > 0 && fineCells > cells && box.min() == Coord(0) && box.max() == Coord(cells),
                 "Expected a cubic coarse SDF with fewer nodes than the fine SDF.");
    const double h = coarse.mean->voxelSize().x();
    const double ratio = double(fineCells) / cells;
    const int samples = std::min(2 * int(std::ceil(.5 * ratio)), 24);
    const double priorSlope = double(fineSigma) / fineEll;
    Fit result = makeFit(*coarse.mean, fineEll);
    auto diag = result.precisionDiag->getAccessor();
    auto off = result.precisionOff->getAccessor();
    auto ell = coarse.ell->getConstAccessor();
    auto sigma = coarse.sigma->getConstAccessor();

    // Keep only the two adjacent XY planes, independent of the fine grid's volume.
    std::vector<Moments> previous(size_t(cells) * cells), current(previous.size());
    for (int z = 0; z <= cells; ++z)
    {
        if (z < cells)
        {
            tbb::parallel_for(0, cells, [&](int y)
            {
                auto src = fine.getConstAccessor();
                auto dst = coarse.mean->getConstAccessor();
                auto amp = coarse.sigma->getConstAccessor();
                for (int x = 0; x < cells; ++x)
                {
                    const Coord cell(x, y, z);
                    auto& m = current[size_t(y) * cells + x];
                    bool hasResidual = false;
                    for (int k = 0; k < 8 && !hasResidual; ++k)
                        hasResidual = amp.getValue(cell.offsetBy(k & 1, (k >> 1) & 1, k >> 2)) != fineSigma;
                    m = hasResidual ? sampleCell(src, dst, cell, ratio, h, samples) : Moments{};
                }
            });
        }
        for (int y = 0; y <= cells; ++y)
            for (int x = 0; x <= cells; ++x)
            {
                const Coord node(x, y, z);
                Moments pooled;
                if (sigma.getValue(node) != fineSigma)
                    for (int k = 0; k < 8; ++k)
                    {
                        const Coord c = node.offsetBy(-(k & 1), -((k >> 1) & 1), -(k >> 2));
                        if (c.x() < 0 || c.y() < 0 || c.z() < 0 || c.x() >= cells || c.y() >= cells || c.z() >= cells) continue;
                        const auto& sample = (k & 4 ? previous : current)[size_t(c.y()) * cells + c.x()];
                        pooled.first += sample.first;
                        pooled.second += sample.second;
                        pooled.count += sample.count;
                    }
                const M3 q = fitPrecision(pooled, ell.getValue(node), fineEll, priorSlope * priorSlope, result);
                diag.setValue(node, openvdb::Vec3s(float(q(0, 0)), float(q(1, 1)), float(q(2, 2))));
                off.setValue(node, openvdb::Vec3s(float(q(0, 1)), float(q(0, 2)), float(q(1, 2))));
            }
        previous.swap(current);
    }
    return result;
}

Fit fitMoments(const MeshDistanceField& mesh, MeshGPISLOD::Result& coarse, float fineSpacing,
               float fineSigma, float fineEll, int samplesPerCell, bool fitValueVariance)
{
    FALCOR_CHECK(coarse.mean && coarse.sigma && coarse.ell && std::isfinite(fineSpacing) && fineSpacing > 0.f &&
                 std::isfinite(fineSigma) && fineSigma >= 0.f && std::isfinite(fineEll) && fineEll > 0.f,
                 "Invalid surface moment fit inputs.");
    const auto moments = MeshMaterial::collectSurfaceMoments(mesh, *coarse.mean, samplesPerCell);
    FALCOR_CHECK(!moments.empty(), "No mesh surface observations for the GPIS moment fit.");
    const auto box = coarse.mean->evalActiveVoxelBoundingBox();
    const double h = coarse.mean->voxelSize().x();
    const double priorVar = double(fineSigma) * fineSigma;
    const double priorGrad = priorVar / (double(fineEll) * fineEll);
    // The tent spans one coarse cell on each side. Limit weakly observed directions to
    // a finite support and keep the tensor positive definite after float quantization.
    const double longest = std::max(h, double(fineEll));
    const double shortest = std::max(.5 * fineSpacing, longest / 512.);
    const double qMin = 1. / (longest * longest), qMax = 1. / (shortest * shortest);
    Fit result = makeFit(*coarse.mean, fineEll);
    auto diag = result.precisionDiag->getAccessor();
    auto off = result.precisionOff->getAccessor();
    auto amp = coarse.sigma->getAccessor();
    auto ell = coarse.ell->getConstAccessor();
    int64_t clampedShort = 0, clampedLong = 0;
    for (auto it = box.begin(); it; ++it)
    {
        const Coord p = *it;
        const double scalarEll = ell.getValue(p);
        includeLength(result, scalarEll);
        // With no surface observations use the spatially varying scalar ACF fit.
        M3 q = M3::identity() * (1. / (scalarEll * scalarEll));
        const auto found = moments.find(p);
        if (found != moments.end())
        {
            const auto& m = found->second;
            const double inv = 1. / m.weight;
            const M3 covariance = m.second * inv - outer(m.first * inv) + M3::identity() * priorGrad;
            if (fitValueVariance)
            {
                const double mean = m.valueFirst * inv;
                const double var = std::max(0., m.valueSecond * inv - mean * mean);
                amp.setValue(p, float(std::sqrt(priorVar + var)));
            }
            const double sigma = amp.getValue(p);
            if (sigma > 0.)
            {
                // Project the covariance onto admissible precision matrices in the
                // Frobenius norm. Preserve the eigenvalues' absolute scale.
                M3 frame;
                V3 eigen;
                FALCOR_CHECK(openvdb::math::diagonalizeSymmetricMatrix(covariance, frame, eigen),
                             "Could not diagonalize the surface gradient covariance.");
                q = M3::zero();
                for (int i = 0; i < 3; ++i)
                {
                    const double raw = eigen[i] / (sigma * sigma);
                    clampedShort += raw > qMax;
                    clampedLong += raw < qMin;
                    const double precision = std::clamp(raw, qMin, qMax);
                    q += outer(frame.col(i)) * precision;
                    includeLength(result, 1. / std::sqrt(precision));
                }
            }
        }
        diag.setValue(p, openvdb::Vec3s(float(q(0, 0)), float(q(1, 1)), float(q(2, 2))));
        off.setValue(p, openvdb::Vec3s(float(q(0, 1)), float(q(0, 2)), float(q(1, 2))));
    }
    coarse.mean->insertMeta("gpis.momentFit", openvdb::StringMetadata(fitValueVariance ? "surface" : "gradient"));
    coarse.mean->insertMeta("gpis.momentNodes", openvdb::Int64Metadata(int64_t(moments.size())));
    coarse.mean->insertMeta("gpis.clampedShortAxes", openvdb::Int64Metadata(clampedShort));
    coarse.mean->insertMeta("gpis.clampedLongAxes", openvdb::Int64Metadata(clampedLong));
    return result;
}
} // namespace MeshSpatial
