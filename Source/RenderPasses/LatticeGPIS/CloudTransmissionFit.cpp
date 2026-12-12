#include "CloudTransmissionFit.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
#include <tbb/parallel_for.h>

namespace CloudGPISLOD
{
namespace
{
using V3 = openvdb::Vec3d;
using Coord = openvdb::Coord;
constexpr int kSteps = 20;
constexpr double kStep = .02; // dimensionless offset of mu / sigma
constexpr int kSupport = int(3 * kMaxLengthRatio / kMinSpacingRatio);

struct Access
{
    openvdb::FloatGrid::ConstAccessor fine, average, mean, sigma;
    openvdb::Vec3SGrid::ConstAccessor diag, off;
    double spacing;
};

// One normalized value on a 1D flight. Reuse the same Gaussian sequence for
// the two levels. The weight and taper follow varyingWeight in LatticeNoise.slang.
struct Stencil
{
    float u;
    int first = 0, count = 0;
    std::array<float, 2 * kSupport + 1> w;

    float noise(const float* z) const
    {
        float value = 0.f;
        for (int j = 0; j < count; ++j) value += w[j] * z[first + j];
        return value;
    }
};

enum class Field { Fine, Average, Directional };

void stencil(Stencil& s, const Access& grids, const Options& o, V3 p, V3 v, double knot, Field field)
{
    const bool fine = field == Field::Fine;
    const int last = (fine ? o.fineResolution : o.coarseResolution) - 1;
    if (fine) p *= double(last) / (o.coarseResolution - 1);
    s.count = 0;
    s.u = 1.e6f; // exact exterior and vacuum cannot cross
    if (p.x() < 0. || p.y() < 0. || p.z() < 0. || p.x() > last || p.y() > last || p.z() > last) return;
    const Coord base = Coord::floor(p);
    const V3 f = p - base.asVec3d();
    double mu = 0., sigma = 0., ell = 0.;
    for (int i = 0; i < 8; ++i)
    {
        const double w = (i & 1 ? f.x() : 1. - f.x()) * (i & 2 ? f.y() : 1. - f.y()) * (i & 4 ? f.z() : 1. - f.z());
        if (w == 0.) continue;
        const Coord at = base.offsetBy(i & 1, (i >> 1) & 1, i >> 2);
        if (field != Field::Directional)
        {
            const float mean = fine ? grids.fine.getValue(at) : grids.average.getValue(at);
            mu += w * mean;
            if (mean < 5.f * o.sigma) sigma += w * o.sigma;
            ell += w * o.ell;
        }
        else
        {
            mu += w * grids.mean.getValue(at);
            sigma += w * grids.sigma.getValue(at);
            const V3 d(grids.diag.getValue(at)), c(grids.off.getValue(at));
            const double projected = d.dot(v * v) + 2. * c.dot(V3(v.x()*v.y(), v.x()*v.z(), v.y()*v.z()));
            ell += w * std::clamp(1. / std::sqrt(projected), double(kMinLengthRatio) * o.ell, double(kMaxLengthRatio) * o.ell);
        }
    }
    if (sigma <= 0.) return;
    s.u = float(mu / sigma);
    const double ratio = grids.spacing / ell;
    const int radius = std::min(kSupport, int(std::ceil(3. / ratio)));
    const int center = int(std::floor(knot));
    s.first = center - radius + kSupport;
    const double normalization = .893243842 * std::sqrt(ratio);
    for (int j = center - radius; j <= center + radius; ++j)
    {
        const double x = std::abs(knot - j) * ratio;
        const double t = std::clamp(2. * (3. - x), 0., 1.);
        s.w[s.count++] = float(normalization * std::exp(-x*x) * t*t * (3. - 2.*t));
    }
}

// For a constant local offset delta, the path survives iff min(F / sigma) > -delta.
// Histograms evaluate every candidate from the same trajectories. Condition on
// starting in free space by dividing prefix survival by the starting count.
struct Survival
{
    std::array<std::array<int64_t, 3>, 2 * kSteps + 1> bins{};

    void add(int prefix, double minimum)
    {
        if (minimum <= -kSteps * kStep) return;
        const int first = minimum > kSteps * kStep ? 0 : kSteps + 1 + int(std::floor(-minimum / kStep));
        if (first <= 2 * kSteps) ++bins[first][prefix];
    }

    double best(int64_t starts, const std::array<int64_t, 3>& fine) const
    {
        if (!fine[0]) return 0.;
        double score = 1.e30, delta = 0.;
        std::array<int64_t, 3> sums{};
        for (int i = 0; i <= 2 * kSteps; ++i)
        {
            for (int j = 0; j < 3; ++j) sums[j] += bins[i][j];
            if (!sums[0]) continue;
            const double offset = (i - kSteps) * kStep;
            double error = .001 * offset * offset; // Prefer small changes when survival is insensitive.
            for (int j = 1; j <= 2; ++j)
            {
                const double diff = double(sums[j]) / sums[0] - double(fine[j]) / fine[0];
                error += diff * diff * (double(fine[0]) / starts);
            }
            if (error < score) { score = error; delta = offset; }
        }
        return delta;
    }
};

struct PathMinima
{
    float positive = 1.e6f, negative = 1.e6f;

    void update(const Stencil& s, const float* z)
    {
        const float noise = s.noise(z);
        positive = std::min(positive, s.u + noise);
        negative = std::min(negative, s.u - noise);
    }
};

struct Offsets { double directional, average; };

Offsets offsetsAt(const Access& grids, const Options& o, Coord node, double h)
{
    // Stratify local lines on the sphere. Each line has two measured prefixes,
    // length 0.75 and 1.5 coarse cells, capped at 4 and 8 prior lengths.
    constexpr int lines = 24;
    const double length = std::min(1.5 * h, 8. * o.ell);
    const double knots = length / grids.spacing;
    const int steps = 2 * std::max(4, int(std::ceil(2. * knots)));
    std::vector<Stencil> fine(steps + 1), directional(steps + 1), average(steps + 1);
    std::vector<float> z(2 * kSupport + int(std::ceil(knots)) + 2);
    std::mt19937 rng(uint32_t(node.x()) * 73856093u ^ uint32_t(node.y()) * 19349663u ^ uint32_t(node.z()) * 83492791u);
    std::normal_distribution<float> normal;
    std::uniform_real_distribution<double> uniform(0., 1.);
    std::array<int64_t, 3> ref{};
    Survival fitted, fixed;
    for (int line = 0; line < lines; ++line)
    {
        const double y = 1. - (2. * line + 1.) / lines, radius = std::sqrt(1. - y*y), phi = 2.399963229728653 * line;
        const V3 dir(radius * std::cos(phi), y, radius * std::sin(phi));
        const double dx = uniform(rng) - .5, dy = uniform(rng) - .5, dz = uniform(rng) - .5;
        const V3 center = node.asVec3d() + V3(dx, dy, dz);
        const double phase = uniform(rng);
        for (int i = 0; i <= steps; ++i)
        {
            const double t = double(i) / steps;
            const V3 p = center + dir * ((t - .5) * length / h);
            const double knot = phase + t * knots;
            stencil(fine[i], grids, o, p, dir, knot, Field::Fine);
            stencil(directional[i], grids, o, p, dir, knot, Field::Directional);
            stencil(average[i], grids, o, p, dir, knot, Field::Average);
        }
        for (int path = 0; path < o.transmissionSamples; path += 2)
        {
            for (auto& value : z) value = normal(rng);
            // Share all lines and random draws, but optimize each coarse model
            // against its own survival histogram, including its own vacuum mask.
            PathMinima reference, d, a;
            for (int i = 0; i <= steps; ++i)
            {
                reference.update(fine[i], z.data());
                d.update(directional[i], z.data());
                a.update(average[i], z.data());
                if (i % (steps / 2) == 0)
                {
                    const int j = i / (steps / 2);
                    ref[j] += int(reference.positive > 0.f) + int(reference.negative > 0.f);
                    fitted.add(j, d.positive);
                    fitted.add(j, d.negative);
                    fixed.add(j, a.positive);
                    fixed.add(j, a.negative);
                }
            }
        }
    }
    const int64_t starts = int64_t(lines) * o.transmissionSamples;
    return {fitted.best(starts, ref), fixed.best(starts, ref)};
}
} // namespace

void fitTransmission(Result& fields, const Options& o)
{
    fields.calibrated = fields.mean->deepCopy();
    fields.calibrated->setName("mean_calibrated_L1");
    fields.averageCalibrated = fields.average->deepCopy();
    fields.averageCalibrated->setName("average_calibrated_L1");
    const double h = fields.mean->voxelSize().x();
    const double spacing = fields.fine->metaValue<float>("cloud.latticeSpacing");
    const float vacuum = 5.f * o.sigma;
    // The directional fit starts only on occupied average-density nodes. Its
    // adjusted length can put a dilute node below the extinction cutoff.
    std::vector<Coord> active;
    for (auto it = fields.average->cbeginValueOn(); it; ++it)
        if (*it < vacuum)
        {
            const auto box = it.getBoundingBox();
            for (auto p = box.begin(); p; ++p) active.push_back(*p);
        }
    std::vector<float> means(active.size()), averages(active.size());
    tbb::parallel_for(tbb::blocked_range<size_t>(0, active.size(), 16), [&](const auto& range)
    {
        const Access access{fields.fine->getConstAccessor(), fields.average->getConstAccessor(),
                            fields.mean->getConstAccessor(), fields.sigma->getConstAccessor(),
                            fields.precisionDiag->getConstAccessor(), fields.precisionOff->getConstAccessor(), spacing};
        for (size_t i = range.begin(); i < range.end(); ++i)
        {
            const Coord p = active[i];
            const auto delta = offsetsAt(access, o, p, h);
            means[i] = float(access.mean.getValue(p) + delta.directional * access.sigma.getValue(p));
            // Fixed-prior nodes encode exact vacuum by their mean, so keep
            // occupied nodes below the sentinel even after a positive offset.
            averages[i] = std::min(float(access.average.getValue(p) + delta.average * o.sigma), std::nextafter(vacuum, 0.f));
        }
    });
    auto store = [&](const openvdb::FloatGrid::Ptr& grid, const std::vector<float>& values)
    {
        auto write = grid->getAccessor();
        for (size_t i = 0; i < active.size(); ++i) write.setValue(active[i], values[i]);
        grid->insertMeta("cloud.transmissionSamples", openvdb::Int32Metadata(o.transmissionSamples));
    };
    store(fields.calibrated, means);
    store(fields.averageCalibrated, averages);
}
} // namespace CloudGPISLOD
