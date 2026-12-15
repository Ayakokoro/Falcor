#include "MeshACFPairs.h"
#include "Core/Error.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <tbb/parallel_for.h>
#include <utility>

namespace MeshSpatial
{
namespace
{
using Coord = openvdb::Coord;
using Access = openvdb::FloatGrid::ConstAccessor;

// Along a coordinate line the trilinear field is piecewise linear. Interpolate
// the other two axes first, retaining the exact axial knots for root finding.
struct Line
{
    const Access& grid;
    int axis, cells;
    Coord p00{0}, p10{0}, p01{0}, p11{0};
    double u, v;

    Line(const Access& grid_, int axis_, double x, double y, int cells_)
        : grid(grid_), axis(axis_), cells(cells_)
    {
        const int a = (axis + 1) % 3, b = (axis + 2) % 3;
        p00[a] = std::min(int(x), cells - 1);
        p00[b] = std::min(int(y), cells - 1);
        p10 = p01 = p11 = p00;
        ++p10[a]; ++p01[b]; ++p11[a]; ++p11[b];
        u = x - p00[a];
        v = y - p00[b];
    }

    double knot(int k)
    {
        p00[axis] = p10[axis] = p01[axis] = p11[axis] = k;
        const double a = grid.getValue(p00), b = grid.getValue(p10);
        const double c = grid.getValue(p01), d = grid.getValue(p11);
        return (1. - v) * (a + u * (b - a)) + v * (c + u * (d - c));
    }

    double value(double t)
    {
        const int k = std::min(int(t), cells - 1);
        const double a = knot(k);
        return a + (t - k) * (knot(k + 1) - a);
    }
};

struct Observations
{
    int count = 0;
    double mx = 0., my = 0., xx = 0., yy = 0., xy = 0., distance = 0., prior = 0.;

    void add(double x, double y, double separation, double ell)
    {
        ++count;
        const double dx = x - mx, dy = y - my;
        mx += dx / count;
        my += dy / count;
        xx += dx * (x - mx);
        yy += dy * (y - my);
        xy += dx * (y - my);
        distance += separation;
        const double t = separation / ell;
        prior += std::exp(-.5 * t * t);
    }

    bool correlation(double variance, double tolerance, int minimum, double& target) const
    {
        if (count < minimum || std::min(xx, yy) <= count * tolerance * tolerance) return false;
        // Add the fine GP at each sample's actual separation, after centering
        // the deterministic residuals separately at the two ends of the pair.
        const double denom = std::sqrt((xx + count * variance) * (yy + count * variance));
        target = std::clamp((xy + variance * prior) / denom, -1., 1.);
        return true;
    }
};

struct Crossing
{
    double position, residual;
    int node, entering;
};

// Keys are the two nearest axial coarse nodes and a type. Type zero is a
// translated voxel pair. The four combinations of crossing signs are distinct.
using Groups = std::map<std::array<int, 3>, std::array<Observations, 2>>;
using Intervals = std::vector<std::pair<int, int>>;

void crossingsOnLine(Line& fine, Line& mean, const Intervals& intervals, double ratio, std::vector<Crossing>& hits)
{
    hits.clear();
    for (const auto& [first, last] : intervals)
    {
        int previous = -1;
        double left = 0.;
        for (int i = first; i <= last; ++i)
        {
            const double right = fine.knot(i);
            if (right == 0.) continue;
            // One exact zero between opposite signs contributes once. Ignore
            // tangencies and coincident intervals with no unique intersection.
            if (previous >= 0 && i - previous <= 2 && (left < 0.) != (right < 0.))
            {
                const double root = i - previous == 2 ? double(i - 1) : previous + left / (left - right);
                const double position = root / ratio;
                hits.push_back({position, -mean.value(position), int(std::lround(position)), int(right < 0.)});
            }
            previous = i;
            left = right;
        }
    }
}

void pairCrossings(const std::vector<Crossing>& hits, double width, int range, double ell, int fold, Groups& groups)
{
    // Two monotone cursors bound the admissible targets. On highly corrugated
    // lines sample up to 32 of them per source, including both extremes.
    size_t first = 0, last = 0;
    for (const auto& a : hits)
    {
        while (first < hits.size() && hits[first].position - a.position < 1.5) ++first;
        last = std::max(first, last);
        while (last < hits.size() && hits[last].position - a.position <= range) ++last;
        const size_t count = std::min<size_t>(32, last - first);
        for (size_t i = 0; i < count; ++i)
        {
            const auto& b = hits[first + (count == 1 ? 0 : i * (last - first - 1) / (count - 1))];
            groups[{a.node, b.node, 1 + 2 * a.entering + b.entering}][fold].add(
                a.residual, b.residual, (b.position - a.position) * width, ell);
        }
    }
}

void collectColumn(const Access& src, const Access& dst, Coord column, int axis, int fineCells, int cells, int range,
                   double width, double variance, double ell, std::vector<AcfPair>& output)
{
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    const double ratio = double(fineCells) / cells;
    // The transverse patch extends by .9 cells per axis. Within half an
    // axial cell, the distance to its center is < 1.4 cells. For a 1-Lipschitz
    // SDF add one cell for the voxel band and two fine spacings for rounding
    // and trilinear interpolation. Only scan fine knots inside these runs.
    Coord p;
    p[u] = int(std::lround(column[u] * ratio));
    p[v] = int(std::lround(column[v] * ratio));
    std::vector<int> active;
    Intervals runs;
    for (int i = 0; i <= cells; )
    {
        p[axis] = int(std::lround(i * ratio));
        const double gap = std::abs(src.getValue(p)) / width - (2.5 + 2. / ratio);
        if (gap > 0.)
        {
            i += std::max(1, int(std::min(gap, double(cells))));
            continue;
        }
        active.push_back(i);
        const int lo = std::max(0, int(std::floor((i - .5) * ratio)) - 1);
        const int hi = std::min(fineCells, int(std::ceil((i + .5) * ratio)) + 1);
        if (!runs.empty() && runs.back().second + 1 >= lo)
            runs.back().second = hi;
        else
            runs.emplace_back(lo, hi);
        ++i;
    }
    if (active.empty()) return;

    Groups groups;
    std::vector<Crossing> hits;
    const double missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> residual(cells + 1, missing);
    for (int j = -3; j <= 3; ++j)
        for (int i = -3; i <= 3; ++i)
        {
            const double x = column[u] + .3 * i, y = column[v] + .3 * j;
            if (x < 0. || y < 0. || x > cells || y > cells) continue;
            // Hold out a quarter of rays before accumulating either statistic.
            const int fold = int(((j + 3) * 7 + (i + 3)) % 4 == 0);
            Line fine(src, axis, x * ratio, y * ratio, fineCells);
            Line mean(dst, axis, x, y, cells);
            crossingsOnLine(fine, mean, runs, ratio, hits);
            pairCrossings(hits, width, range, ell, fold, groups);
            for (int a : active)
            {
                const double d = fine.value(a * ratio);
                residual[a] = std::abs(d) <= width ? d - mean.knot(a) : missing;
            }
            // Keep both endpoints close to the fine surface. Include the exact
            // range limit once if it is not a power of two.
            for (int a : active)
            {
                if (!std::isfinite(residual[a])) continue;
                for (int lag = 2; lag <= cells - a; lag = std::min(range, lag * 2))
                {
                    if (std::isfinite(residual[a + lag]))
                        groups[{a, a + lag, 0}][fold].add(residual[a], residual[a + lag], lag * width, ell);
                    if (lag == range) break;
                }
            }
        }

    const double tolerance = 8. * std::numeric_limits<float>::epsilon() * width;
    for (const auto& [key, folds] : groups)
    {
        const Observations& train = folds[0];
        double target, validation = 0.;
        if (!train.correlation(variance, tolerance, 8, target)) continue;
        const bool heldOut = folds[1].correlation(variance, tolerance, 4, validation);
        Coord a = column, b = column;
        a[axis] = key[0];
        b[axis] = key[1];
        output.push_back({a, b, axis, key[2] != 0, train.distance / train.count, target, validation,
                          train.count, heldOut ? folds[1].count : 0});
    }
}
} // namespace

std::vector<AcfPair> collectAcfPairs(const openvdb::FloatGrid& fine, const openvdb::FloatGrid& mean,
                                    float fineSigma, float fineEll, int rangeCells)
{
    const int cells = mean.evalActiveVoxelBoundingBox().max().x();
    const int fineCells = fine.evalActiveVoxelBoundingBox().max().x();
    const double width = mean.voxelSize().x();
    FALCOR_CHECK(cells > 0 && fineCells > cells && width > 0. && fineSigma >= 0.f && fineEll > 0.f && rangeCells >= 2,
                 "Invalid long-range ACF inputs.");
    const int range = std::min(rangeCells, cells);
    if (range < 2) return {};
    // A row owns all its buckets and accessors. Concatenate rows in spatial
    // order so downstream reductions are independent of the TBB schedule.
    std::vector<std::vector<AcfPair>> rows(3 * (cells + 1));
    tbb::parallel_for(0, int(rows.size()), [&](int index)
    {
        auto src = fine.getConstAccessor(), dst = mean.getConstAccessor();
        const int axis = index / (cells + 1);
        Coord column(0);
        column[(axis + 2) % 3] = index % (cells + 1);
        for (int i = 0; i <= cells; ++i)
        {
            column[(axis + 1) % 3] = i;
            collectColumn(src, dst, column, axis, fineCells, cells, range, width, double(fineSigma) * fineSigma, fineEll, rows[index]);
        }
    });
    size_t count = 0;
    for (const auto& row : rows) count += row.size();
    std::vector<AcfPair> result;
    result.reserve(count);
    for (const auto& row : rows) result.insert(result.end(), row.begin(), row.end());
    return result;
}
} // namespace MeshSpatial
