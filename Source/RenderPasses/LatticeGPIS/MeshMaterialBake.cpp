#include "MeshMaterialBake.h"
#include "MeshDistanceField.h"
#include "Core/Error.h"
#include "Utils/Image/Bitmap.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <ostream>
#include <tbb/parallel_for.h>
#include <type_traits>

namespace MeshMaterial
{
namespace
{
using V3 = openvdb::Vec3d;
using V2 = openvdb::Vec2d;
using Coord = openvdb::Coord;
constexpr int tileSize = 8;
constexpr int kFeatures = 7; // G / h, three components of grad G, up to three position coordinates

double logit(double x)
{
    x = std::clamp(x, 1.e-5, 1. - 1.e-5);
    return std::log(x / (1. - x));
}

// Scalar maps are linear data. The albedo map is sRGB. Both are filtered
// in linear space and may use different resolutions on the same UV atlas.
template<bool Scalar>
class Texture
{
    using Sample = std::conditional_t<Scalar, double, V3>;

public:
    explicit Texture(const std::filesystem::path& path)
    {
        using namespace Falcor;
        auto bitmap = Bitmap::createFromFile(path, true);
        FALCOR_CHECK(bitmap, "Could not read material texture '{}'.", path);
        const ResourceFormat format = bitmap->getFormat();
        const bool gray = format == ResourceFormat::R8Unorm;
        const bool bgra = format == ResourceFormat::BGRX8Unorm || format == ResourceFormat::BGRA8Unorm;
        FALCOR_CHECK(
            gray || bgra || format == ResourceFormat::RGBA8Unorm, "Expected an 8-bit grayscale or RGB(A) material texture: '{}'.", path
        );
        width = int(bitmap->getWidth());
        height = int(bitmap->getHeight());
        std::array<float, 256> linear;
        for (int i = 0; i < 256; ++i)
        {
            const double x = i / 255.;
            linear[i] = float(Scalar ? x : (x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4)));
        }
        pixels.resize(size_t(width) * height);
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
            {
                const uint8_t* p = bitmap->getData() + size_t(y) * bitmap->getRowPitch() + size_t(x) * (gray ? 1 : 4);
                auto& pixel = pixels[size_t(y) * width + x];
                const float red = linear[p[bgra ? 2 : 0]];
                if constexpr (Scalar)
                    pixel = red;
                else
                    pixel = gray ? openvdb::Vec3s(red) : openvdb::Vec3s(red, linear[p[1]], linear[p[bgra ? 0 : 2]]);
            }
    }

    Sample sample(const V2& uv) const
    {
        // Assimp has already flipped V. Match a top-down texture, mip 0, bilinear wrap.
        const double x = (uv.x() - std::floor(uv.x())) * width - .5;
        const double y = (uv.y() - std::floor(uv.y())) * height - .5;
        const int ix = int(std::floor(x)), iy = int(std::floor(y));
        const double fx = x - ix, fy = y - iy;
        auto fetch = [&](int i, int j) { return Sample(pixels[size_t((j + height) % height) * width + (i + width) % width]); };
        return (fetch(ix, iy) * (1. - fx) + fetch(ix + 1, iy) * fx) * (1. - fy) +
               (fetch(ix, iy + 1) * (1. - fx) + fetch(ix + 1, iy + 1) * fx) * fy;
    }

private:
    int width = 0, height = 0;
    std::vector<std::conditional_t<Scalar, float, openvdb::Vec3s>> pixels;
};

struct MaterialMaps
{
    Texture<false> albedo;
    std::optional<Texture<true>> roughness, metallic;
};

struct Vertex
{
    V3 p;
    V2 uv;
}; // p in material cell coordinates; UV is face-local
struct Polygon
{
    // A triangle clipped against six planes has at most nine vertices.
    std::array<Vertex, 12> v;
    int size = 0;
};

Polygon clip(const Polygon& in, int axis, double plane, bool keepAbove)
{
    Polygon out;
    if (!in.size)
        return out;
    Vertex a = in.v[in.size - 1];
    double da = a.p[axis] - plane;
    for (int i = 0; i < in.size; ++i)
    {
        const Vertex& b = in.v[i];
        const double db = b.p[axis] - plane;
        if ((da < 0. && db > 0.) || (da > 0. && db < 0.))
        {
            const double t = da / (da - db);
            Vertex hit{a.p + (b.p - a.p) * t, a.uv + (b.uv - a.uv) * t};
            hit.p[axis] = plane;
            out.v[out.size++] = hit;
        }
        if (keepAbove ? db >= 0. : db <= 0.)
            out.v[out.size++] = b;
        a = b;
        da = db;
    }
    return out;
}

// Clip one axis at a time. A long diagonal triangle visits just the Y intervals
// overlapped by each X slice, then just the Z intervals overlapped by that column.
template<int Axis, typename Visitor>
void visit(const Polygon& p, int span, const Coord& lower, const Coord& upper, Coord cell, Visitor& visitor)
{
    double a = p.v[0].p[Axis], b = a;
    for (int i = 1; i < p.size; ++i)
    {
        a = std::min(a, p.v[i].p[Axis]);
        b = std::max(b, p.v[i].p[Axis]);
    }
    const int first = int(std::clamp(std::floor(a / span), double(lower[Axis]), double(upper[Axis])));
    const int last = int(std::clamp(std::floor(b / span), double(lower[Axis]), double(upper[Axis])));
    for (int k = first; k <= last; ++k)
    {
        auto slice = clip(clip(p, Axis, double(k) * span, true), Axis, (double(k) + 1.) * span, false);
        if (slice.size < 3)
            continue;
        cell[Axis] = k;
        if constexpr (Axis < 2)
            visit<Axis + 1>(slice, span, lower, upper, cell, visitor);
        else
            visitor(cell, slice);
    }
}

struct Face
{
    std::array<Vertex, 3> vertices;
    V3 normal; // signed-distance gradient in world coordinates on this triangle's interior

    Polygon polygon() const
    {
        Polygon p;
        p.size = 3;
        std::copy(vertices.begin(), vertices.end(), p.v.begin());
        return p;
    }
};
struct Piece
{
    Vertex a, b, c;
    V3 normal;
    double area; // material-cell units squared
};
template<int Channels>
struct Cell
{
    Coord ijk;
    // One RGB block, an optional RM block, then the optional residual factor.
    static constexpr int blocks = Channels == 5 ? 2 : 1;
    std::array<V3, blocks * (2 + kFeatures) + (Channels == 5 ? 5 : 2)> value;
    double area = 0.;
    int64_t count = 0;
};

uint32_t mix(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
double uniform(uint32_t& state)
{
    return (double(mix(++state)) + .5) / 4294967296.;
}

// The last three features are positions in material-cell units. Surface samples
// can constrain a slope along a tilted sheet while providing almost no evidence
// across it. Penalize extrapolation in the weak directions of their covariance.
void regularizePosition(double (&matrix)[kFeatures][kFeatures])
{
    constexpr int offset = kFeatures - 3;
    constexpr double weakStd = .01, observedStd = .05;
    constexpr double weakRidge = 1.e-3, observedRidge = 1.e-7;

    using M3 = openvdb::math::Mat3<double>;
    M3 covariance;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j)
            covariance(i, j) = covariance(j, i) = matrix[offset + i][offset + j];

    // Normalize for the eigensolver's absolute tolerance. If the trace is tiny
    // all three directions get the same ridge, including for a single sample.
    const double trace = covariance(0, 0) + covariance(1, 1) + covariance(2, 2);
    M3 frame = M3::identity();
    V3 variance(0.);
    if (trace > weakStd * weakStd)
    {
        FALCOR_CHECK(openvdb::math::diagonalizeSymmetricMatrix(covariance * (1. / trace), frame, variance),
                     "Could not diagonalize the surface position covariance.");
        variance *= trace;
    }

    // R = Q diag(r) Q^T. Keep the old XYZ ridge on well-observed directions,
    // e.g. across two separated sheets. Only the lower triangle is needed.
    for (int i = 0; i < 3; ++i)
        matrix[offset + i][offset + i] += observedRidge;
    for (int k = 0; k < 3; ++k)
    {
        const double sigma = std::sqrt(std::max(0., variance[k]));
        const double t = std::clamp((sigma - weakStd) / (observedStd - weakStd), 0., 1.);
        const double extra = (weakRidge - observedRidge) * (1. - t) * (1. - t) * (1. + 2. * t);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j <= i; ++j)
                matrix[offset + i][offset + j] += extra * frame(i, k) * frame(j, k);
    }
}

template<int Channels>
struct Moments
{
    using Output = std::array<double, Channels>;
    using Slopes = std::array<Output, kFeatures>;
    Moments(int layerAxis, bool materialNoise) : featureCount(layerAxis == 3 ? 7 : (layerAxis < 0 ? 4 : 5)), fitNoise(materialNoise) {}
    const int featureCount;
    const bool fitNoise;
    double mass = 0., meanX[kFeatures] = {}, xx[kFeatures][kFeatures] = {};
    Slopes xu{};
    double uu[Channels][Channels] = {};
    Output mean{}, u{};

    void add(const std::array<double, kFeatures>& feature, const Output& sample, double w)
    {
        // Weighted, centered moments avoid cancellation for nearly constant regressors.
        const double previousMass = mass;
        mass += w;
        const double fraction = w / mass;
        const double update = previousMass * fraction;
        Output deltaU;
        for (int i = 0; i < Channels; ++i)
        {
            mean[i] += (sample[i] - mean[i]) * fraction;
            deltaU[i] = logit(sample[i]) - u[i];
            u[i] += deltaU[i] * fraction;
        }
        if (fitNoise)
            for (int i = 0; i < Channels; ++i)
                for (int j = 0; j <= i; ++j)
                    uu[i][j] += update * deltaU[i] * deltaU[j];
        double delta[kFeatures];
        for (int j = 0; j < featureCount; ++j)
        {
            delta[j] = feature[j] - meanX[j];
            meanX[j] += delta[j] * fraction;
            for (int k = 0; k <= j; ++k)
                xx[j][k] += update * delta[j] * delta[k];
            for (int channel = 0; channel < Channels; ++channel)
                xu[j][channel] += update * delta[j] * deltaU[channel];
        }
    }

    void solveNoise(Cell<Channels>& cell, const Slopes& slopes) const
    {
        // Centered population covariance of U - W X. With regularized slopes,
        // Cov(X, U - W X) is generally nonzero, so keep both cross terms.
        Slopes xr = xu;
        for (int a = 0; a < featureCount; ++a)
            for (int b = 0; b < featureCount; ++b)
                for (int i = 0; i < Channels; ++i)
                    xr[a][i] -= slopes[b][i] * xx[std::max(a, b)][std::min(a, b)];
        double cov[Channels][Channels] = {};
        for (int i = 0; i < Channels; ++i)
            for (int j = 0; j <= i; ++j)
            {
                double s = uu[i][j];
                for (int a = 0; a < featureCount; ++a)
                    s -= slopes[a][i] * xu[a][j] + xr[a][i] * slopes[a][j];
                cov[i][j] = s / mass;
            }

        // Semidefinite Cholesky. Constant colors and perfectly correlated
        // channels need zero pivots, not diagonal jitter. Clamp only roundoff
        // beyond the Cauchy-Schwarz bound on each remaining column.
        double scale = 1.;
        for (int i = 0; i < Channels; ++i)
            scale = std::max(scale, uu[i][i] / mass);
        const double tolerance = 64. * std::numeric_limits<double>::epsilon() * scale;
        double l[Channels][Channels] = {};
        for (int k = 0; k < Channels; ++k)
        {
            if (cov[k][k] <= tolerance) continue;
            l[k][k] = std::sqrt(cov[k][k]);
            for (int i = k + 1; i < Channels; ++i)
            {
                const double bound = std::sqrt(std::max(0., cov[i][i]));
                l[i][k] = std::clamp(cov[i][k] / l[k][k], -bound, bound);
                for (int j = k + 1; j <= i; ++j)
                    cov[i][j] -= l[i][k] * l[j][k];
            }
        }
        const int offset = Cell<Channels>::blocks * (2 + featureCount);
        cell.value[offset] = V3(l[0][0], l[1][1], l[2][2]);
        cell.value[offset + 1] = V3(l[1][0], l[2][0], l[2][1]);
        if constexpr (Channels == 5)
        {
            cell.value[offset + 2] = V3(l[3][0], l[3][1], l[3][2]);
            cell.value[offset + 3] = V3(l[4][0], l[4][1], l[4][2]);
            cell.value[offset + 4] = V3(l[3][3], l[4][3], l[4][4]);
        }
    }

    void solve(Cell<Channels>& cell, double sdfSpacing) const
    {
        cell.value.fill(V3(0.));
        double matrix[kFeatures][kFeatures] = {};
        Slopes rhs;
        for (int i = 0; i < featureCount; ++i)
        {
            for (int c = 0; c < Channels; ++c)
                rhs[i][c] = xu[i][c] / mass;
            for (int j = 0; j <= i; ++j)
                matrix[i][j] = xx[i][j] / mass;
        }
        if (featureCount == kFeatures) regularizePosition(matrix);
        else if (featureCount == 5) matrix[4][4] += 1.e-6;
        if (featureCount == kFeatures || fitNoise)
        {
            // Reuse the XYZ fit's geometry ridge for stochastic materials.
            // Weakly observed gradients otherwise amplify accidental correlations
            // with the texture when sampled away from the training surface.
            // The mean residual may span many geometry cells.
            matrix[0][0] += 1.e-3 * std::max(1., matrix[0][0]);
            for (int i = 1; i < 4; ++i)
                matrix[i][i] += 1.e-3;
        }
        else
            for (int i = 0; i < 4; ++i)
                matrix[i][i] += 1.e-6;
        // One Cholesky factorization for all channels in logit space.
        for (int i = 0; i < featureCount; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                double s = matrix[i][j];
                for (int k = 0; k < j; ++k)
                    s -= matrix[i][k] * matrix[j][k];
                matrix[i][j] = i == j ? std::sqrt(s) : s / matrix[j][j];
            }
            for (int c = 0; c < Channels; ++c)
            {
                for (int k = 0; k < i; ++k)
                    rhs[i][c] -= rhs[k][c] * matrix[i][k];
                rhs[i][c] /= matrix[i][i];
            }
        }
        Output intercept = u;
        for (int i = featureCount - 1; i >= 0; --i)
            for (int c = 0; c < Channels; ++c)
            {
                for (int j = i + 1; j < featureCount; ++j)
                    rhs[i][c] -= rhs[j][c] * matrix[j][i];
                rhs[i][c] /= matrix[i][i];
                intercept[c] -= rhs[i][c] * meanX[i];
            }
        if (fitNoise) solveNoise(cell, rhs);
        for (double& c : rhs[0]) c /= sdfSpacing; // Stored c multiplies a world-distance residual.
        auto store = [&](int index, const Output& v)
        {
            cell.value[index] = V3(v[0], v[1], v[2]);
            if constexpr (Channels == 5)
                cell.value[2 + featureCount + index] = V3(v[3], v[4], 0.);
        };
        store(0, mean);
        store(1, intercept);
        for (int i = 0; i < featureCount; ++i)
            store(2 + i, rhs[i]);
    }
};

struct GeometrySample
{
    double mu;
    V3 gradient;
};
GeometrySample evaluate(const openvdb::FloatGrid::ConstAccessor& access, V3 p, int sdfResolution, double sdfSpacing)
{
    Coord cell;
    V3 f;
    for (int k = 0; k < 3; ++k)
    {
        const double t = std::clamp(p[k], 0., double(sdfResolution - 1));
        cell[k] = std::min(int(t), sdfResolution - 2);
        f[k] = t - cell[k];
    }
    GeometrySample v{0., V3(0.)};
    for (int z = 0; z <= 1; ++z)
        for (int y = 0; y <= 1; ++y)
            for (int x = 0; x <= 1; ++x)
            {
                const double c = access.getValue(cell.offsetBy(x, y, z));
                const double wx = x ? f.x() : 1. - f.x(), wy = y ? f.y() : 1. - f.y(), wz = z ? f.z() : 1. - f.z();
                v.mu += c * wx * wy * wz;
                v.gradient += c * V3((x ? 1. : -1.) * wy * wz, (y ? 1. : -1.) * wx * wz, (z ? 1. : -1.) * wx * wy);
            }
    v.gradient /= sdfSpacing;
    return v;
}

struct SampleStats
{
    double area = 0.;
    int64_t count = 0;
};

// The same per-cell quadrature is used for material regression and surface
// moments. Its sequence depends only on the cell and the ordered fragments.
template<typename Visitor>
SampleStats sampleCell(const Coord& ijk, const std::vector<Piece>& pieces, int samplesPerCell, Visitor visitor)
{
    SampleStats stats;
    for (const auto& piece : pieces)
        stats.area += piece.area;
    uint32_t rng = mix(uint32_t(ijk.x())) ^ mix(uint32_t(ijk.y()) + 0x73a6u) ^ mix(uint32_t(ijk.z()) + 0xba57u);
    for (const auto& piece : pieces)
    {
        const int count = std::max(1, int(std::ceil(samplesPerCell * (piece.area / stats.area))));
        const double weight = piece.area / count;
        for (int i = 0; i < count; ++i)
        {
            // Uniform triangle area via sqrt barycentrics. Stratify the first coordinate.
            const double r = std::sqrt((i + uniform(rng)) / count), s = uniform(rng);
            const double b = r * (1. - s), c = r * s;
            const V3 p = piece.a.p + (piece.b.p - piece.a.p) * b + (piece.c.p - piece.a.p) * c;
            visitor(piece, p, b, c, weight);
        }
        stats.count += count;
    }
    return stats;
}

template<int Channels>
Cell<Channels> fitCell(
    const Coord ijk,
    const std::vector<Piece>& pieces,
    const MaterialMaps& maps,
    const openvdb::FloatGrid::ConstAccessor& access,
    double sdfSpacing,
    int sdfResolution,
    int materialResolution,
    int samplesPerCell,
    int layerAxis,
    bool materialNoise
)
{
    Moments<Channels> sums(layerAxis, materialNoise);
    auto add = [&](const Piece& piece, const V3& p, double b, double c, double weight)
    {
        const V2 uv = piece.a.uv + (piece.b.uv - piece.a.uv) * b + (piece.c.uv - piece.a.uv) * c;
        const V3 node = p * (double(sdfResolution - 1) / materialResolution);
        const auto coarse = evaluate(access, node, sdfResolution, sdfSpacing);
        const V3 d = piece.normal - coarse.gradient;
        const V3 local = p - (ijk.asVec3d() + V3(.5));
        const double q = layerAxis >= 0 && layerAxis < 3 ? local[layerAxis] : local.x();
        const std::array<double, kFeatures> features = {-coarse.mu / sdfSpacing, d.x(), d.y(), d.z(), q, local.y(), local.z()};
        const V3 rgb = maps.albedo.sample(uv);
        std::array<double, Channels> sample = {rgb.x(), rgb.y(), rgb.z()};
        if constexpr (Channels == 5)
        {
            sample[3] = maps.roughness->sample(uv);
            sample[4] = maps.metallic->sample(uv);
        }
        sums.add(features, sample, weight);
    };
    const auto stats = sampleCell(ijk, pieces, samplesPerCell, add);
    Cell<Channels> cell;
    cell.ijk = ijk;
    cell.area = stats.area;
    cell.count = stats.count;
    sums.solve(cell, sdfSpacing);
    return cell;
}

struct Tile
{
    Coord origin;
    std::vector<size_t> triangles;
};

template<typename Visitor>
void visitTileCells(const Tile& tile, const std::vector<Face>& faces, int resolution, Visitor visitor)
{
    std::array<std::vector<Piece>, tileSize * tileSize * tileSize> pieces;
    const Coord lo = tile.origin;
    const Coord hi(
        std::min(resolution - 1, lo.x() + tileSize - 1),
        std::min(resolution - 1, lo.y() + tileSize - 1),
        std::min(resolution - 1, lo.z() + tileSize - 1)
    );
    for (size_t id : tile.triangles)
    {
        const Face& face = faces[id];
        auto collect = [&](const Coord& ijk, const Polygon& poly)
        {
            const Coord local = ijk - lo;
            auto& bucket = pieces[(local.z() * tileSize + local.y()) * tileSize + local.x()];
            const Vertex& a = poly.v[0];
            for (int j = 2; j < poly.size; ++j)
            {
                const Vertex &b = poly.v[j - 1], &c = poly.v[j];
                const double area = .5 * (b.p - a.p).cross(c.p - a.p).length();
                if (area > 0.)
                    bucket.push_back({a, b, c, face.normal, area});
            }
        };
        visit<0>(face.polygon(), 1, lo, hi, Coord(0), collect);
    }
    for (int i = 0; i < int(pieces.size()); ++i)
        if (!pieces[i].empty())
        {
            const Coord ijk = lo.offsetBy(i % tileSize, (i / tileSize) % tileSize, i / (tileSize * tileSize));
            visitor(ijk, pieces[i]);
        }
}

template<int Channels>
void fitTile(
    const Tile& tile,
    std::vector<Cell<Channels>>& results,
    const std::vector<Face>& faces,
    const MaterialMaps& maps,
    const openvdb::FloatGrid& sdf,
    double sdfSpacing,
    int sdfResolution,
    int materialResolution,
    int samplesPerCell,
    int layerAxis,
    bool materialNoise
)
{
    const auto access = sdf.getConstAccessor();
    visitTileCells(tile, faces, materialResolution, [&](const Coord& ijk, const std::vector<Piece>& pieces)
    {
        results.push_back(fitCell<Channels>(ijk, pieces, maps, access, sdfSpacing, sdfResolution, materialResolution, samplesPerCell,
                                            layerAxis, materialNoise));
    });
}

template<int Channels, typename Commit>
void fitTiles(
    std::vector<Tile>& tiles,
    const std::vector<Face>& faces,
    const MaterialMaps& maps,
    const openvdb::FloatGrid& sdf,
    double sdfSpacing,
    int sdfResolution,
    int materialResolution,
    int samplesPerCell,
    int layerAxis,
    bool materialNoise,
    Commit commit
)
{
    for (size_t first = 0; first < tiles.size(); first += 64)
    {
        const size_t end = std::min(first + 64, tiles.size());
        std::vector<std::vector<Cell<Channels>>> results(end - first);
        tbb::parallel_for(first, end, [&](size_t i)
        {
            fitTile(tiles[i], results[i - first], faces, maps, sdf, sdfSpacing, sdfResolution, materialResolution, samplesPerCell,
                    layerAxis, materialNoise);
        });
        for (size_t i = first; i < end; ++i)
        {
            commit(results[i - first]);
            tiles[i] = {};
        }
    }
}

std::vector<Tile> makeTiles(
    const MeshDistanceField& mesh,
    const V3& origin,
    double width,
    int resolution,
    std::vector<Face>& faces
)
{
    faces.reserve(mesh.triangleCount());
    std::map<Coord, std::vector<size_t>> bins;
    const Coord lastTile((resolution - 1) / tileSize);
    for (size_t i = 0; i < mesh.triangleCount(); ++i)
    {
        const auto tri = mesh.texturedTriangle(i);
        Face face;
        face.normal = V3(tri.sdfGradient.x, tri.sdfGradient.y, tri.sdfGradient.z);
        for (int j = 0; j < 3; ++j)
        {
            const auto& p = tri.positions[j];
            const V3 world(p.x, p.y, p.z);
            V3 index = (world - origin) / width;
            // MeshSDF stores its node spacing/origin as floats. Snap only roundoff at an
            // exterior domain face, so an unpadded coplanar mesh face retains its area.
            const double tolerance = 4. * std::numeric_limits<float>::epsilon() * resolution;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (index[axis] < 0. && index[axis] >= -tolerance)
                    index[axis] = 0.;
                if (index[axis] > resolution && index[axis] <= resolution + tolerance)
                    index[axis] = resolution;
            }
            face.vertices[j] = {index, V2(tri.texCoords[j].x, tri.texCoords[j].y)};
        }
        faces.push_back(face);
        auto add = [&](const Coord& tile, const Polygon&) { bins[tile].push_back(i); };
        visit<0>(face.polygon(), tileSize, Coord(0), lastTile, Coord(0), add);
    }
    std::vector<Tile> tiles;
    tiles.reserve(bins.size());
    for (auto& [tile, triangles] : bins)
        tiles.push_back({Coord(tile.x() * tileSize, tile.y() * tileSize, tile.z() * tileSize), std::move(triangles)});
    return tiles;
}

constexpr int tileNodes = tileSize + 1;
using MomentTile = std::array<SurfaceMoments, tileNodes * tileNodes * tileNodes>;

void sampleMomentTile(
    const Tile& tile, const std::vector<Face>& faces, const openvdb::FloatGrid& mean, int cells, double h, int samplesPerCell,
    MomentTile& nodes
)
{
    const auto access = mean.getConstAccessor();
    visitTileCells(tile, faces, cells, [&](const Coord& ijk, const std::vector<Piece>& pieces)
    {
        const Coord local = ijk - tile.origin;
        const int base = local.x() + tileNodes * (local.y() + tileNodes * local.z());
        auto add = [&](const Piece& piece, const V3& p, double, double, double area)
        {
            const auto coarse = evaluate(access, p, cells + 1, h);
            const V3 d = piece.normal - coarse.gradient;
            const openvdb::math::Mat3<double> dd(d * d.x(), d * d.y(), d * d.z());
            const double worldArea = area * h * h;
            V3 f = p - ijk.asVec3d();
            for (int a = 0; a < 3; ++a)
                f[a] = std::clamp(f[a], 0., 1.);
            // The eight tent weights form a partition of unity, including
            // samples on a face or on the boundary of the padded domain.
            for (int z = 0; z <= 1; ++z)
                for (int y = 0; y <= 1; ++y)
                    for (int x = 0; x <= 1; ++x)
                    {
                        const double w = worldArea * (x ? f.x() : 1. - f.x()) * (y ? f.y() : 1. - f.y()) * (z ? f.z() : 1. - f.z());
                        auto& node = nodes[base + x + tileNodes * (y + tileNodes * z)];
                        node.weight += w;
                        node.first += d * w;
                        node.second += dd * w;
                        node.valueFirst -= coarse.mu * w;
                        node.valueSecond += coarse.mu * coarse.mu * w;
                    }
        };
        sampleCell(ijk, pieces, samplesPerCell, add);
    });
}
} // namespace

void writeJointSamples(std::ostream& out, const MeshDistanceField& mesh, const V3& origin, double width,
                       int cells, int samplesPerCell, const std::filesystem::path& albedo)
{
    const Texture<false> texture(albedo);
    std::vector<Face> faces;
    const auto tiles = makeTiles(mesh, origin, width, cells, faces);
    FALCOR_CHECK(!tiles.empty(), "No surface samples in the joint GPIS domain.");
    using Record = std::array<float, 10>;
    // Bound temporary memory independently of the number of occupied cells. TBB
    // scheduling cannot change the order of the records or the stratification.
    for (size_t first = 0; first < tiles.size(); first += 32)
    {
        const size_t end = std::min(first + 32, tiles.size());
        std::vector<std::vector<Record>> batches(end - first);
        tbb::parallel_for(first, end, [&](size_t i)
        {
            visitTileCells(tiles[i], faces, cells, [&](const Coord& cell, const std::vector<Piece>& pieces)
            {
                sampleCell(cell, pieces, samplesPerCell, [&](const Piece& piece, const V3& p, double b, double c, double weight)
                {
                    const V2 uv = piece.a.uv + (piece.b.uv - piece.a.uv) * b + (piece.c.uv - piece.a.uv) * c;
                    const V3 rgb = texture.sample(uv), pos = origin + p * width;
                    const V3& n = piece.normal;
                    batches[i - first].push_back({float(pos.x()), float(pos.y()), float(pos.z()),
                        float(n.x()), float(n.y()), float(n.z()), float(rgb.x()), float(rgb.y()), float(rgb.z()),
                        float(weight * width * width)});
                });
            });
        });
        for (const auto& batch : batches)
            if (!batch.empty()) out.write(reinterpret_cast<const char*>(batch.data()), batch.size() * sizeof(Record));
        FALCOR_CHECK(out.good(), "Failed to write joint GPIS surface records.");
    }
}

SurfaceMomentMap collectSurfaceMoments(const MeshDistanceField& mesh, const openvdb::FloatGrid& mean, int samplesPerCell)
{
    const auto box = mean.evalActiveVoxelBoundingBox();
    const int cells = box.dim().x() - 1;
    const double h = mean.voxelSize().x();
    FALCOR_CHECK(
        cells > 0 && cells <= INT32_MAX / tileSize && box.min() == Coord(0) && box.dim() == Coord(cells + 1) &&
            std::isfinite(h) && h > 0. && samplesPerCell > 0,
        "Surface moments require a cubic MeshSDF grid and a positive sample count."
    );
    std::vector<Face> faces;
    auto tiles = makeTiles(mesh, mean.indexToWorld(Coord(0)), h, cells, faces);
    SurfaceMomentMap result;
    // Bounded per-tile storage includes the positive boundary nodes. Merge
    // shared nodes in fixed tile order independent of TBB scheduling.
    for (size_t first = 0; first < tiles.size(); first += 64)
    {
        const size_t end = std::min(first + 64, tiles.size());
        std::vector<MomentTile> moments(end - first);
        tbb::parallel_for(first, end, [&](size_t i)
        {
            sampleMomentTile(tiles[i], faces, mean, cells, h, samplesPerCell, moments[i - first]);
        });
        for (size_t i = first; i < end; ++i)
        {
            const auto& nodes = moments[i - first];
            for (int j = 0; j < int(nodes.size()); ++j)
            {
                const auto& src = nodes[j];
                if (src.weight <= 0.) continue;
                const Coord p = tiles[i].origin.offsetBy(j % tileNodes, j / tileNodes % tileNodes, j / (tileNodes * tileNodes));
                auto& dst = result[p];
                dst.weight += src.weight;
                dst.first += src.first;
                dst.second += src.second;
                dst.valueFirst += src.valueFirst;
                dst.valueSecond += src.valueSecond;
            }
            tiles[i] = {};
        }
    }
    FALCOR_CHECK(!result.empty(), "Mesh has no positive-area surface inside the baked domain.");
    return result;
}

openvdb::GridPtrVec bake(
    const MeshDistanceField& mesh,
    const openvdb::FloatGrid& sdf,
    int materialResolution,
    int samplesPerCell,
    const std::filesystem::path& albedoOverride,
    int layerAxis,
    bool materialNoise,
    const std::filesystem::path& roughnessMap,
    const std::filesystem::path& metallicMap
)
{
    FALCOR_CHECK(
        materialResolution > 0 && materialResolution <= INT32_MAX / tileSize && samplesPerCell > 0,
        "Expected positive material resolution and samples per cell."
    );
    FALCOR_CHECK(layerAxis >= -1 && layerAxis <= 3, "Invalid material position mode.");
    const auto texturePath = albedoOverride.empty() ? mesh.getBaseColorTexturePath() : albedoOverride;
    FALCOR_CHECK(
        mesh.hasTexCoords() && !texturePath.empty(),
        "Material baking needs UVs and one shared external albedo texture (or a texture override)."
    );
    FALCOR_CHECK(roughnessMap.empty() == metallicMap.empty(), "Supply both roughness and metallic maps to bake PBR materials.");
    const bool pbr = !roughnessMap.empty();
    MaterialMaps maps{Texture<false>(texturePath), {}, {}};
    if (pbr)
    {
        maps.roughness.emplace(roughnessMap);
        maps.metallic.emplace(metallicMap);
    }
    const auto box = sdf.evalActiveVoxelBoundingBox();
    const int sdfResolution = box.dim().x();
    FALCOR_CHECK(
        sdfResolution >= 2 && box.min() == Coord(0) && box.dim() == Coord(sdfResolution),
        "Material baking needs the full cubic MeshSDF grid."
    );
    const double sdfSpacing = sdf.voxelSize().x(), width = sdfSpacing * (sdfResolution - 1) / materialResolution;
    const V3 origin = sdf.indexToWorld(Coord(0));
    std::vector<Face> faces;
    auto tiles = makeTiles(mesh, origin, width, materialResolution, faces);

    std::vector<const char*> names = {"mat_albedo", "mat_u0", "mat_c", "mat_bx", "mat_by", "mat_bz"};
    if (layerAxis == 3)
        names.insert(names.end(), {"mat_px", "mat_py", "mat_pz"});
    else if (layerAxis >= 0)
        names.push_back("mat_layer");
    const size_t rmOffset = names.size();
    if (pbr)
    {
        names.insert(names.end(), {"mat_rm", "mat_rm_u0", "mat_rm_c", "mat_rm_bx", "mat_rm_by", "mat_rm_bz"});
        if (layerAxis == 3)
            names.insert(names.end(), {"mat_rm_px", "mat_rm_py", "mat_rm_pz"});
        else if (layerAxis >= 0)
            names.push_back("mat_rm_layer");
    }
    if (materialNoise)
    {
        names.insert(names.end(), {"mat_noise_diag", "mat_noise_lower"});
        if (pbr)
            names.insert(names.end(), {"mat_noise_r", "mat_noise_m", "mat_noise_rm"});
    }
    std::vector<openvdb::Vec3SGrid::Ptr> grids;
    auto transform = openvdb::math::Transform::createLinearTransform(width);
    transform->postTranslate(origin + V3(.5 * width));
    for (const auto* name : names)
    {
        auto g = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.f));
        g->setName(name);
        g->setTransform(transform);
        grids.push_back(g);
    }
    double area = 0.;
    V3 totalColor(0.), totalRM(0.);
    int64_t sampleCount = 0;
    auto commit = [&](const auto& cells)
    {
        for (const auto& c : cells)
        {
            area += c.area;
            totalColor += c.area * c.value[0];
            if (pbr) totalRM += c.area * c.value[rmOffset];
            sampleCount += c.count;
        }
        for (size_t j = 0; j < grids.size(); ++j)
        {
            auto access = grids[j]->getAccessor();
            for (const auto& c : cells)
                access.setValueOn(c.ijk, openvdb::Vec3s(c.value[j]));
        }
    };
    // Specialize the per-sample loops and temporary cell storage for RGB-only bakes.
    if (pbr)
        fitTiles<5>(tiles, faces, maps, sdf, sdfSpacing, sdfResolution, materialResolution, samplesPerCell, layerAxis, materialNoise, commit);
    else
        fitTiles<3>(tiles, faces, maps, sdf, sdfSpacing, sdfResolution, materialResolution, samplesPerCell, layerAxis, materialNoise, commit);
    FALCOR_CHECK(area > 0., "Mesh has no positive-area surface inside the baked domain.");
    const V3 mean = totalColor / area;
    grids[0]->tree().root().setBackground(openvdb::Vec3s(mean), true);
    grids[1]->tree().root().setBackground(openvdb::Vec3s(logit(mean.x()), logit(mean.y()), logit(mean.z())), true);
    grids[0]->insertMeta("material_version", openvdb::Int32Metadata(layerAxis == 3 ? 2 : 1));
    if (pbr)
    {
        const V3 rm = totalRM / area;
        grids[rmOffset]->tree().root().setBackground(openvdb::Vec3s(rm), true);
        grids[rmOffset + 1]->tree().root().setBackground(openvdb::Vec3s(logit(rm.x()), logit(rm.y()), 0.f), true);
        grids[0]->insertMeta("material_pbr_version", openvdb::Int32Metadata(1));
    }
    if (materialNoise)
        grids[0]->insertMeta("material_noise_version", openvdb::Int32Metadata(1));
    grids[0]->insertMeta("material_resolution", openvdb::Int32Metadata(materialResolution));
    grids[0]->insertMeta("material_layer_axis", openvdb::Int32Metadata(layerAxis));
    grids[0]->insertMeta("material_surface_area", openvdb::DoubleMetadata(area * width * width));
    grids[0]->insertMeta("material_sample_count", openvdb::Int64Metadata(sampleCount));
    return openvdb::GridPtrVec(grids.begin(), grids.end());
}
} // namespace MeshMaterial
