#pragma once

#include <openvdb/openvdb.h>
#include <openvdb/tools/Interpolation.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

// Read-only source functions from the Tungsten ensemble scenes and coffee-mug-spatial-average.
// All samples and procedural ramps use world coordinates. Keep the field alive until the
// last sampler has finished. VDB accessors cache tree paths and belong to one worker each.
class SourceField
{
    using Grid = openvdb::FloatGrid;
    using Accessor = Grid::ConstUnsafeAccessor;
    using Vec = openvdb::Vec3d;
    using Coord = openvdb::Coord;

    enum class Kind { Quadratic, Linear, Dragon, Coffee };
    struct Ramp
    {
        int axis = 0;
        double start = 0., inverseSpan = 1., logMin = 0., delta = 0., base = 1.;

        Ramp() = default;
        Ramp(int axis_, double low, double high, double from, double to, double base_ = 1.)
            : axis(axis_), start(from), inverseSpan(1. / (to - from)), logMin(std::log1p(low)),
              delta(std::log1p(high) - logMin), base(base_) {}

        float operator()(const Vec& p) const
        {
            const double u = std::clamp((p[axis] - start) * inverseSpan, 0., 1.);
            return float(base * std::expm1(logMin + u * delta));
        }
    };

    // The six grids use normalize_size=false, uniform voxel spacing and Y rotations.
    // Tungsten's positive Y rotation maps +X to (cos(angle), 0, sin(angle)).
    struct IndexMap
    {
        Vec translate, lo, hi;
        double c = 1., s = 0., scale = 1.;

        void set(const Grid& g, const Vec& pos, double size, double yaw, bool clampToGrid)
        {
            const Vec origin = g.indexToWorld(Vec(0.));
            const Vec step = g.indexToWorld(Vec(1.)) - origin;
            const double h = std::min({step.x(), step.y(), step.z()});
            if (!(h > 0.)) throw std::runtime_error("Invalid Tungsten grid spacing");
            const double angle = yaw * (3.14159265358979323846 / 180.);
            scale = 1. / (h * size);
            c = std::cos(angle) * scale;
            s = yaw == 180. ? 0. : std::sin(angle) * scale;
            translate = Vec(-c * pos.x() - s * pos.z(), -scale * pos.y(), s * pos.x() - c * pos.z()) - origin / h;
            const auto box = g.evalActiveVoxelBoundingBox();
            lo = clampToGrid ? box.min().asVec3d() + Vec(2.) : Vec(-1.e30);
            hi = clampToGrid ? box.max().asVec3d() - Vec(2.) : Vec(1.e30);
        }
        Vec operator()(double x, double y, double z) const
        {
            return Vec(std::clamp(c * x + s * z + translate.x(), lo.x(), hi.x()),
                       std::clamp(scale * y + translate.y(), lo.y(), hi.y()),
                       std::clamp(c * z - s * x + translate.z(), lo.z(), hi.z()));
        }
    };

    Kind mKind = Kind::Quadratic;
    Grid::Ptr mMean, mAux;
    IndexMap mIndex, mAuxIndex;
    Ramp mSigma, mLength;
    float mOffset = 0.f;

    static Grid::Ptr load(const std::string& path, const std::string& name, bool* hasColor = nullptr)
    {
        openvdb::io::File file(path);
        file.open();
        if (hasColor) *hasColor = file.hasGrid("Cd");
        auto grid = openvdb::gridPtrCast<Grid>(file.readGrid(name));
        file.close();
        if (!grid || grid->empty()) throw std::runtime_error("Expected a nonempty float grid " + name + " in " + path);
        return grid;
    }

public:
    SourceField(const std::string& gpisScenesDir, const std::string& objectName)
    {
        openvdb::initialize();
        const std::string root = gpisScenesDir + "/";
        std::string path;
        Vec pos(0.);
        double size = 1., yaw = 0.;
        if (objectName == "black" || objectName == "white")
        {
            path = root + "chess-set/chess-set-" + objectName + ".vdb";
            pos = Vec(0., .5, 0.);
            size = .3;
            const bool black = objectName == "black";
            mSigma = black ? Ramp(0, 0., 4.5, -1., 1., .02) : Ramp(0, 4., 0., -1., 1., .02);
            mLength = black ? Ramp(1, .01, 1., -1., 1., .2) : Ramp(0, 1., .01, -1., 1., .02);
        }
        else if (objectName == "rhino")
        {
            mKind = Kind::Linear;
            path = root + "statue/rhino-1024.vdb";
            pos = Vec(-.2, 0., 0.);
            size = 1.7;
            yaw = 30.;
            mSigma = Ramp(1, .05, .0016, 0., .6);
            mLength = Ramp(1, .1, .032, 0., .6);
        }
        else if (objectName == "bressant")
        {
            path = root + "statue/bressant-1024.vdb";
            pos = Vec(1.4, 0., 0.);
            size = 1.1;
            yaw = -10.;
            mOffset = -.005f;
            mSigma = Ramp(1, .05, .0022, 0., .6);
            mLength = Ramp(1, .32, .07, 0., .6);
        }
        else if (objectName == "dragon")
        {
            mKind = Kind::Dragon;
            path = root + "dragon/dragon.vdb";
            pos = Vec(0., .37, 0.);
            size = .01;
            yaw = 180.;
            mAux = load(root + "dragon/dragon-sdf.vdb", "sdf");
            mSigma = Ramp(1, 3., .1, 0., 1.33);
            mLength = Ramp(0, .0316, .223, -.5, 0.);
        }
        else if (objectName == "coffee")
        {
            mKind = Kind::Coffee;
            path = root + "coffee-mug/cup-3.vdb";
            pos = Vec(.1, .03, .1);
            size = .3;
            mOffset = -.005f;
            bool color;
            mAux = load(path, "variance", &color);
            mAuxIndex.set(*mAux, pos, size, yaw, !color);
        }
        else throw std::invalid_argument("Unsupported Tungsten object " + objectName);

        bool color;
        mMean = load(path, mKind == Kind::Dragon ? "ls_dragon" : "mean", &color);
        mIndex.set(*mMean, pos, size, yaw, !color);
        // request_sdf doubles the index spacing but keeps the original active bounds.
        if (mKind == Kind::Dragon)
        {
            mIndex.lo *= 2.;
            mIndex.hi *= 2.;
        }
    }

    struct Sampler
    {
        explicit Sampler(const SourceField& src)
            : field(src), values(src.mMean->getConstUnsafeAccessor()),
              aux((src.mAux ? src.mAux : src.mMean)->getConstUnsafeAccessor()) {}

        float mean(double x, double y, double z) const
        {
            const Vec p = field.mIndex(x, y, z);
            if (field.mKind == Kind::Linear) return openvdb::tools::BoxSampler::sample(values, p);
            // Undo roundoff of decimal sample spacings stored as VDB floats.
            const Coord i(int(std::nearbyint(p.x())), int(std::nearbyint(p.y())), int(std::nearbyint(p.z())));
            const bool aligned = std::abs(p.x()-i.x()) < 1.e-4 && std::abs(p.y()-i.y()) < 1.e-4 && std::abs(p.z()-i.z()) < 1.e-4;
            if (field.mKind == Kind::Dragon)
            {
                // Tungsten uses truncation toward zero for the active detail test.
                const Coord key = aligned ? i : Coord(int(p.x()), int(p.y()), int(p.z()));
                float detail;
                if (values.probeValue(key, detail))
                    return aligned ? detail : openvdb::tools::QuadraticSampler::sample(values, p);
                if (aligned) return halfGrid(i);
                return openvdb::tools::QuadraticSampler::sample(aux, p * .5);
            }
            const float v = aligned ? values.getValue(i) : openvdb::tools::QuadraticSampler::sample(values, p);
            return v + field.mOffset;
        }

        std::array<float, 2> kernel(double x, double y, double z) const
        {
            if (field.mKind == Kind::Coffee)
            {
                const float a = openvdb::tools::BoxSampler::sample(aux, field.mAuxIndex(x,y,z));
                return a < .05f ? std::array<float,2>{a * .05f, .025f * .1f}
                                : std::array<float,2>{a * .4f, .025f * .2f};
            }
            const Vec p(x,y,z);
            return {field.mSigma(p), field.mLength(p)};
        }

    private:
        const SourceField& field;
        Accessor values, aux;

        // OpenVDB fits the quadratic at floor(p) + {-1,0,1} in Z, Y, X order.
        // A fine dragon node is an integer or half-integer in each coarse axis.
        static float midpoint(float left, float center, float right)
        {
            const float a = float(.5 * (left + right) - center);
            const float b = .5f * (right - left);
            return float(.5 * (.5 * a + b) + center);
        }

        float halfGrid(Coord fine) const
        {
            const int x = int(std::floor(.5 * fine.x()));
            const int y = int(std::floor(.5 * fine.y()));
            const int z = int(std::floor(.5 * fine.z()));
            auto zLine = [&](int u, int v) {
                const float center = aux.getValue(Coord(u,v,z));
                if (2*z == fine.z()) return center;
                const float lo = aux.getValue(Coord(u,v,z-1));
                return midpoint(lo, center, aux.getValue(Coord(u,v,z+1)));
            };
            auto yLine = [&](int u) {
                const float center = zLine(u,y);
                if (2*y == fine.y()) return center;
                return midpoint(zLine(u,y-1), center, zLine(u,y+1));
            };
            const float center = yLine(x);
            if (2*x == fine.x()) return center;
            return midpoint(yLine(x-1), center, yLine(x+1));
        }
    };

    Sampler sampler() const { return Sampler(*this); }
};

