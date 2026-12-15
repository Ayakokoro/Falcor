#include "MeshSpatialFit.h"
#include "MeshMaterialBake.h"
#include "MeshACFPairs.h"
#include "Core/Error.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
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

    double value(const V3& p) const
    {
        auto row = [&](int i) { return f[i] + p.x() * (f[i + 1] - f[i]); };
        const double a = row(0) + p.y() * (row(2) - row(0));
        const double b = row(4) + p.y() * (row(6) - row(4));
        return a + p.z() * (b - a);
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

namespace
{
// Preserve all 43 legacy candidates. Above .84 the long length grows
// rapidly, so take .005 steps and include any requested off-grid endpoint.
constexpr int kLegacySteps = 42;
constexpr int kSplitCapacity = kLegacySteps + 1 + 30;
using LossTable = std::array<double, kSplitCapacity>;

struct SplitCandidates
{
    LossTable beta{};
    int count = 0;

    explicit SplitCandidates(float limit)
    {
        FALCOR_CHECK(limit >= 0.f && limit <= MeshSDF::kMaxAcfSplit, "Expected an ACF split limit in [0, 0.99].");
        for (int i = 0; i < kSplitCapacity; ++i)
        {
            const double b = i <= kLegacySteps ? .02 * i : .84 + .005 * (i - kLegacySteps);
            beta[count++] = float(b) > limit ? double(limit) : b;
            if (float(b) >= limit) break;
        }
    }
};

// Each far observation couples two coarse nodes. Only incident nodes need
// the local loss curve after the original, plane-by-plane fit.
struct RangeNode
{
    Coord coord;
    std::array<float, kSplitCapacity> local{}, validation{};
    std::vector<size_t> incident;
    double counts[2] = {};
    double pairs = 0., validationPairs = 0.;
    int initial = 0, current = 0;
};

struct RangeEdge
{
    size_t a, b;
    double varianceA, varianceB; // Squared directional lengths before splitting.
    double distance2, target, validationTarget, weight;
    int count, validationCount;
    bool surface;
};

// Normalized overlap of two 1D Gaussian convolution kernels with unequal
// widths. At equal widths this reduces to exp(-d^2 / (2 ell^2)).
double predictedCorrelation(const RangeEdge& e, double betaA, double betaB)
{
    auto overlap = [&](double rate)
    {
        const double u = e.varianceA / (1. + rate * betaA);
        const double v = e.varianceB / (1. + rate * betaB);
        const double sum = u + v;
        return std::sqrt(2. * std::sqrt(u * v) / sum) * std::exp(-e.distance2 / sum);
    };
    return (2. * overlap(2.5) + 5. * overlap(-1.)) / 7.;
}

struct PairErrors
{
    int64_t pairs = 0, validationPairs = 0;
    double local = 0., fitted = 0., validationLocal = 0., validationFitted = 0., maxDistance = 0.;

    void add(const RangeEdge& e, double before, double after)
    {
        auto squared = [](double x) { return x * x; };
        pairs += e.count;
        validationPairs += e.validationCount;
        local += e.count * squared(before - e.target);
        fitted += e.count * squared(after - e.target);
        if (e.validationCount)
        {
            validationLocal += e.validationCount * squared(before - e.validationTarget);
            validationFitted += e.validationCount * squared(after - e.validationTarget);
        }
        maxDistance = std::max(maxDistance, std::sqrt(e.distance2));
    }

    void write(openvdb::FloatGrid& mean, const std::string& prefix) const
    {
        auto rmse = [](double loss, int64_t n)
        {
            return openvdb::FloatMetadata(n ? float(std::sqrt(loss / double(n))) : 0.f);
        };
        mean.insertMeta(prefix + "Pairs", openvdb::Int64Metadata(pairs));
        mean.insertMeta(prefix + "ValidationPairs", openvdb::Int64Metadata(validationPairs));
        mean.insertMeta(prefix + "MaxDistance", openvdb::FloatMetadata(float(maxDistance)));
        mean.insertMeta(prefix + "LocalRMSE", rmse(local, pairs));
        mean.insertMeta(prefix + "LongRMSE", rmse(fitted, pairs));
        mean.insertMeta(prefix + "ValidationLocalRMSE", rmse(validationLocal, validationPairs));
        mean.insertMeta(prefix + "ValidationLongRMSE", rmse(validationFitted, validationPairs));
    }
};

class RangeFit
{
public:
    explicit RangeFit(const SplitCandidates& candidates) : mCandidates(candidates) {}

    void prepare(const std::vector<AcfPair>& observations, const Fit& spatial)
    {
        auto diag = spatial.precisionDiag->getConstAccessor();
        auto id = [&](const Coord& p)
        {
            auto [it, inserted] = mIndex.emplace(p, mNodes.size());
            if (inserted)
            {
                mNodes.emplace_back();
                mNodes.back().coord = p;
            }
            return it->second;
        };
        mEdges.reserve(observations.size());
        for (const auto& o : observations)
        {
            const size_t a = id(o.a), b = id(o.b);
            mEdges.push_back({a, b, 1. / diag.getValue(o.a)[o.axis], 1. / diag.getValue(o.b)[o.axis],
                              o.distance * o.distance, o.target, o.validationTarget, 0., o.count, o.validationCount, o.surface});
        }
    }

    // Called once per coarse node in the parallel local fit. No insertion or
    // resize takes place here. Each worker writes only its own cost table.
    RangeNode* lookup(const Coord& p)
    {
        const auto& index = mIndex;
        auto it = index.find(p);
        return it == index.end() ? nullptr : &mNodes[it->second];
    }

    void solve(openvdb::FloatGrid& mean, openvdb::FloatGrid& beta, int range, double& localError, double& heldOutError)
    {
        for (size_t i = 0; i < mEdges.size(); ++i)
        {
            auto& e = mEdges[i];
            if (!mNodes[e.a].pairs || !mNodes[e.b].pairs) continue;
            for (const size_t endpoint : {e.a, e.b})
            {
                mNodes[endpoint].incident.push_back(i);
                mNodes[endpoint].counts[e.surface] += e.count;
            }
        }
        // At each endpoint give local, translated and zero-crossing ACF
        // one mean-squared term each. Counts weight bins within a family,
        // so increasing the search radius does not drown out the local fit.
        for (auto& e : mEdges)
        {
            if (!mNodes[e.a].pairs || !mNodes[e.b].pairs) continue;
            e.weight = e.count * (1. / mNodes[e.a].counts[e.surface] + 1. / mNodes[e.b].counts[e.surface]);
        }
        // From an unsplit pair, changing only one end can yield negligible
        // overlap. Also try a wide start and keep the best full objective.
        double best = objective();
        std::vector<int> selected;
        for (const auto& n : mNodes) selected.push_back(n.initial);
        for (bool wide : {false, true})
        {
            if (wide)
                for (auto& n : mNodes)
                    if (!n.incident.empty()) n.current = mCandidates.count - 1;
            for (int sweep = 0; sweep < 5; ++sweep)
                if (!update()) break;
            const double value = objective();
            if (value < best)
            {
                best = value;
                for (size_t i = 0; i < mNodes.size(); ++i) selected[i] = mNodes[i].current;
            }
        }
        auto out = beta.getAccessor();
        int64_t changes = 0;
        for (size_t i = 0; i < mNodes.size(); ++i)
        {
            auto& n = mNodes[i];
            n.current = selected[i];
            if (n.current == n.initial) continue;
            ++changes;
            out.setValue(n.coord, float(mCandidates.beta[n.current]));
            localError += (double(n.local[n.current]) - n.local[n.initial]) * n.pairs;
            heldOutError += (double(n.validation[n.current]) - n.validation[n.initial]) * n.validationPairs;
        }
        PairErrors errors[2];
        for (const auto& e : mEdges)
        {
            if (!e.weight) continue;
            const auto& a = mNodes[e.a];
            const auto& b = mNodes[e.b];
            errors[e.surface].add(e, prediction(e, a.initial, b.initial), prediction(e, a.current, b.current));
        }
        errors[0].write(mean, "gpis.acfVoxel");
        errors[1].write(mean, "gpis.acfSurface");
        mean.insertMeta("gpis.acfRangeCells", openvdb::Int32Metadata(range));
        mean.insertMeta("gpis.acfChangedNodes", openvdb::Int64Metadata(changes));
    }

private:
    double prediction(const RangeEdge& e, int a, int b) const
    {
        return predictedCorrelation(e, mCandidates.beta[a], mCandidates.beta[b]);
    }

    double cost(const RangeEdge& e, int a, int b) const
    {
        const double error = prediction(e, a, b) - e.target;
        return e.weight * error * error;
    }

    double objective() const
    {
        double loss = 0.;
        for (const auto& n : mNodes) loss += n.local[n.current];
        for (const auto& e : mEdges)
            if (e.weight) loss += cost(e, mNodes[e.a].current, mNodes[e.b].current);
        return loss;
    }

    bool update()
    {
        bool changed = false;
        for (size_t i = 0; i < mNodes.size(); ++i)
        {
            auto& n = mNodes[i];
            if (n.incident.empty()) continue;
            LossTable losses{};
            std::copy_n(n.local.begin(), mCandidates.count, losses.begin());
            for (size_t j : n.incident)
            {
                const auto& e = mEdges[j];
                const int a = mNodes[e.a].current, b = mNodes[e.b].current;
                for (int k = 0; k < mCandidates.count; ++k)
                    losses[k] += e.a == i ? cost(e, k, b) : cost(e, a, k);
            }
            const auto best = std::min_element(losses.begin(), losses.begin() + mCandidates.count);
            if (losses[n.current] - *best > 1.e-6)
            {
                n.current = int(best - losses.begin());
                changed = true;
            }
        }
        return changed;
    }

    const SplitCandidates& mCandidates;
    std::map<Coord, size_t> mIndex;
    std::vector<RangeNode> mNodes;
    std::vector<RangeEdge> mEdges;
};

struct AcfResult
{
    double pairs = 0., singleError = 0., multiError = 0.;
    double validationPairs = 0., validationSingle = 0., validationMulti = 0.;
    float split = 0.f;
};

// Estimate the ACF from actual fine knots and the trilinear coarse mean. Sample
// at most 9^3 knots, increasing their separation for large reductions. Clipping
// the window at the asset boundary avoids wrapping or inventing outside pairs.
AcfResult fitNodeAcf(const Access& fine, const Access& mean, const Coord& node, int fineCells, int cells,
                     const V3& diag, const V3& off, double h, double priorVariance, double fineEll,
                     const SplitCandidates& candidates, RangeNode* rangeNode)
{
    constexpr int radius = 4, width = 2 * radius + 1;
    const double ratio = double(fineCells) / cells;
    const int stride = std::max(1, int(std::lround(ratio / radius)));
    Coord first, size;
    for (int a = 0; a < 3; ++a)
    {
        const int center = int(std::lround(node[a] * ratio));
        const int before = std::min(radius, center / stride);
        first[a] = center - before * stride;
        size[a] = before + 1 + std::min(radius, (fineCells - center) / stride);
    }
    double residual[width * width * width];
    auto index = [&](int x, int y, int z) { return x + size.x() * (y + size.y() * z); };
    for (int z = 0; z < size.z(); ++z)
        for (int y = 0; y < size.y(); ++y)
            for (int x = 0; x < size.x(); ++x)
            {
                const Coord p = first.offsetBy(x * stride, y * stride, z * stride);
                const V3 u = p.asVec3d() / ratio;
                Coord c = Coord::floor(u);
                for (int a = 0; a < 3; ++a) c[a] = std::min(c[a], cells - 1);
                residual[index(x, y, z)] = double(fine.getValue(p)) - Cell(mean, c).value(u - c.asVec3d());
            }

    // The two face diagonals distinguish the signs of the off-diagonal
    // precisions. All separations and prior lengths are in world units.
    static const Coord directions[] = {
        {1,0,0}, {0,1,0}, {0,0,1}, {1,1,0}, {1,-1,0}, {1,0,1}, {1,0,-1}, {0,1,1}, {0,1,-1}
    };
    const double tolerance = 4. * std::numeric_limits<float>::epsilon() * h * std::max(ratio, double(radius));
    LossTable losses{}, validation{};
    AcfResult fit;
    for (const auto& direction : directions)
        for (int lag : {1, 2, 4, 3})
        {
            const int dx = direction.x() * lag, dy = direction.y() * lag, dz = direction.z() * lag;
            const int nx = size.x() - std::abs(dx), ny = size.y() - std::abs(dy), nz = size.z() - std::abs(dz);
            const int n = nx * ny * nz;
            if (nx <= 0 || ny <= 0 || nz <= 0 || n < 16) continue;
            double a = 0., b = 0., aa = 0., bb = 0., ab = 0.;
            const int begin = index(std::max(-dx, 0), std::max(-dy, 0), std::max(-dz, 0));
            const int delta = index(dx, dy, dz);
            for (int z = 0; z < nz; ++z)
                for (int y = 0; y < ny; ++y)
                    for (int x = 0; x < nx; ++x)
                    {
                        const int i = begin + index(x, y, z);
                        const double v = residual[i], w = residual[i + delta];
                        a += v; b += w;
                        aa += v * v; bb += w * w; ab += v * w;
                    }

            // Center each overlap separately. Normalize by its two marginal
            // deviations, including the independent fine GP on both sides.
            const double va = std::max(0., (aa - a * a / n) / n);
            const double vb = std::max(0., (bb - b * b / n) / n);
            if (std::min(va, vb) <= tolerance * tolerance) continue;
            const V3 r = direction.asVec3d() * (lag * stride * h);
            const double prior = priorVariance * std::exp(-.5 * r.dot(r) / (fineEll * fineEll));
            const double target = ((ab - a * b / n) / n + prior) / std::sqrt((va + priorVariance) * (vb + priorVariance));
            const double t = .5 * (diag.x() * r.x() * r.x() + diag.y() * r.y() * r.y() + diag.z() * r.z() * r.z())
                           + off.x() * r.x() * r.y() + off.y() * r.x() * r.z() + off.z() * r.y() * r.z();
            // Withhold the third lag from model selection. The same spatial
            // window is used, so this tests interpolation in lag, not new assets.
            auto& errors = lag == 3 ? validation : losses;
            for (int i = 0; i < candidates.count; ++i)
            {
                const double beta = candidates.beta[i];
                const double rho = (2. * std::exp(-t * (1. + 2.5 * beta)) + 5. * std::exp(-t * (1. - beta))) / 7.;
                const double error = rho - target;
                errors[i] += n * error * error;
            }
            if (lag == 3) fit.validationPairs += n;
            else fit.pairs += n;
        }
    // Prefer a single scale for sparse observations, ties or a negligible
    // improvement in pair-weighted mean squared correlation error.
    if (fit.pairs < 128.) return {};
    fit.singleError = fit.multiError = losses.front();
    fit.validationSingle = fit.validationMulti = validation.front();
    const auto best = std::min_element(losses.begin(), losses.begin() + candidates.count);
    int selected = 0;
    if (fit.singleError - *best > 1.e-6 * fit.pairs)
    {
        selected = int(best - losses.begin());
        fit.multiError = *best;
        fit.validationMulti = validation[selected];
        fit.split = float(candidates.beta[selected]);
    }
    if (rangeNode)
    {
        rangeNode->initial = rangeNode->current = selected;
        rangeNode->pairs = fit.pairs;
        rangeNode->validationPairs = fit.validationPairs;
        for (int k = 0; k < candidates.count; ++k)
        {
            rangeNode->local[k] = float(losses[k] / fit.pairs);
            rangeNode->validation[k] = fit.validationPairs ? float(validation[k] / fit.validationPairs) : 0.f;
        }
    }
    return fit;
}
} // namespace

openvdb::FloatGrid::Ptr fitMultiscale(const openvdb::FloatGrid& fine, const MeshGPISLOD::Result& coarse,
                                    const Fit& spatial, float fineSigma, float fineEll, int rangeCells, float splitLimit)
{
    FALCOR_CHECK(rangeCells == 0 || (rangeCells >= 2 && rangeCells <= 64), "Expected an ACF range of 0 or 2..64 coarse cells.");
    FALCOR_CHECK(coarse.mean && coarse.sigma && spatial.precisionDiag && spatial.precisionOff &&
                 std::isfinite(fineSigma) && fineSigma >= 0.f && std::isfinite(fineEll) && fineEll > 0.f,
                 "Invalid multiscale GP fit inputs.");
    const auto box = coarse.mean->evalActiveVoxelBoundingBox();
    const auto source = fine.evalActiveVoxelBoundingBox();
    const int cells = box.max().x(), fineCells = source.max().x();
    FALCOR_CHECK(cells > 0 && fineCells > cells && box.min() == Coord(0) && box.max() == Coord(cells) &&
                 source.min() == Coord(0) && source.max() == Coord(fineCells), "Expected cubic fine and coarse SDF domains.");
    const double h = fine.voxelSize().x();
    const double band = std::sqrt(3.) * std::max(4. * h, coarse.mean->voxelSize().x());
    const SplitCandidates candidates(splitLimit);
    RangeFit range(candidates);
    if (rangeCells)
        range.prepare(collectAcfPairs(fine, *coarse.mean, fineSigma, fineEll, rangeCells), spatial);
    auto result = openvdb::FloatGrid::create(0.f);
    result->setName("acf_split_L1");
    result->setTransform(coarse.mean->transform().copy());
    auto out = result->getAccessor();
    const int n = cells + 1;
    std::vector<AcfResult> plane(size_t(n) * n);
    int64_t fitted = 0, split = 0, extended = 0;
    double single = 0., multi = 0., pairs = 0., sum = 0.;
    double validationSingle = 0., validationMulti = 0., validationPairs = 0.;
    float maximum = 0.f;
    for (int z = 0; z < n; ++z)
    {
        tbb::parallel_for(0, n, [&](int y)
        {
            auto src = fine.getConstAccessor(), mean = coarse.mean->getConstAccessor(), amp = coarse.sigma->getConstAccessor();
            auto diag = spatial.precisionDiag->getConstAccessor(), off = spatial.precisionOff->getConstAccessor();
            for (int x = 0; x < n; ++x)
            {
                const Coord p(x, y, z);
                const double sigma = amp.getValue(p);
                auto& fit = plane[size_t(y) * n + x];
                fit = {};
                if (sigma == 0. || std::abs(mean.getValue(p)) > band + 6. * sigma) continue;
                fit = fitNodeAcf(src, mean, p, fineCells, cells, V3(diag.getValue(p)), V3(off.getValue(p)),
                                 h, double(fineSigma) * fineSigma, fineEll, candidates, rangeCells ? range.lookup(p) : nullptr);
            }
        });
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
            {
                const auto& fit = plane[size_t(y) * n + x];
                out.setValue(Coord(x, y, z), fit.split);
                fitted += fit.pairs > 0.;
                split += fit.split > 0.f;
                extended += fit.split > MeshSDF::kLegacyAcfSplit;
                single += fit.singleError;
                multi += fit.multiError;
                pairs += fit.pairs;
                validationSingle += fit.validationSingle;
                validationMulti += fit.validationMulti;
                validationPairs += fit.validationPairs;
                sum += fit.split;
                maximum = std::max(maximum, fit.split);
            }
    }
    if (rangeCells)
    {
        range.solve(*coarse.mean, *result, rangeCells, multi, validationMulti);
        split = 0;
        extended = 0;
        sum = 0.;
        maximum = 0.f;
        for (auto it = result->cbeginValueOn(); it; ++it)
        {
            split += *it > 0.f;
            extended += *it > MeshSDF::kLegacyAcfSplit;
            sum += *it;
            maximum = std::max(maximum, *it);
        }
    }
    // Training RMSE over observed direction / lag pairs, weighted by pair count.
    coarse.mean->insertMeta("gpis.acfNodes", openvdb::Int64Metadata(fitted));
    coarse.mean->insertMeta("gpis.acfSplitNodes", openvdb::Int64Metadata(split));
    coarse.mean->insertMeta("gpis.acfSplitLimit", openvdb::FloatMetadata(splitLimit));
    coarse.mean->insertMeta("gpis.acfExtendedNodes", openvdb::Int64Metadata(extended));
    coarse.mean->insertMeta("gpis.acfSingleRMSE", openvdb::FloatMetadata(pairs ? float(std::sqrt(single / pairs)) : 0.f));
    coarse.mean->insertMeta("gpis.acfMultiRMSE", openvdb::FloatMetadata(pairs ? float(std::sqrt(std::max(0., multi) / pairs)) : 0.f));
    coarse.mean->insertMeta("gpis.acfValidationPairs", openvdb::Int64Metadata(int64_t(validationPairs)));
    coarse.mean->insertMeta("gpis.acfValidationSingleRMSE",
                            openvdb::FloatMetadata(validationPairs ? float(std::sqrt(validationSingle / validationPairs)) : 0.f));
    coarse.mean->insertMeta("gpis.acfValidationMultiRMSE",
                            openvdb::FloatMetadata(validationPairs ? float(std::sqrt(std::max(0., validationMulti) / validationPairs)) : 0.f));
    coarse.mean->insertMeta("gpis.acfMeanSplit", openvdb::FloatMetadata(fitted ? float(sum / double(fitted)) : 0.f));
    coarse.mean->insertMeta("gpis.acfMaxSplit", openvdb::FloatMetadata(maximum));
    return result;
}
} // namespace MeshSpatial
