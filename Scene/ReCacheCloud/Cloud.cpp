// CPU import for Chen et al.'s cloud2.json. Preserve the VDB narrow band
// and use its half-resolution extended signed distance field elsewhere.
#include "../../Source/RenderPasses/LatticeGPIS/TabulatedGPISFormat.h"
#include <openvdb/openvdb.h>
#include <openvdb/tools/FastSweeping.h>
#include <openvdb/tools/MultiResGrid.h>
#include <openvdb/tools/Interpolation.h>
#include <Imath/half.h>
#include <blosc.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace TabulatedFormat;
using Grid = openvdb::FloatGrid;
using Coord = openvdb::Coord;
using Vec = openvdb::Vec3d;

Grid::Ptr load(const char* file, const char* name)
{
    openvdb::io::File vdb(file);
    vdb.open();
    auto g = openvdb::gridPtrCast<Grid>(vdb.readGrid(name));
    vdb.close();
    if (!g || g->empty()) throw std::runtime_error("Expected a nonempty FloatGrid");
    return g;
}

template<typename T> void write(std::ostream& out, const T& value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

template<typename T> void slab(std::ostream& out, const std::vector<T>& samples)
{
    const size_t bytes = samples.size() * sizeof(T);
    std::vector<char> packed(bytes + BLOSC_MAX_OVERHEAD);
    const int n = blosc_compress_ctx(4, BLOSC_SHUFFLE, sizeof(T), bytes, samples.data(),
                                      packed.data(), packed.size(), "lz4", 0, 4);
    if (n <= 0) throw std::runtime_error("Blosc compression failed");
    write(out, uint32_t(n));
    out.write(packed.data(), n);
}

int main(int argc, char** argv) try
{
    if (argc != 6) throw std::runtime_error("Expected cloud2.vdb, wide-sdf.vdb, output.gpis, mode, sweeps.");
    openvdb::initialize();
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 10);
    auto detail = load(argv[1], "ls_cloud");
    // The grid transform is scale .1, followed by the scene transform
    // scale .1, translate (0,1,0). Thus every mean sample is index aligned.
    if (!detail->indexToWorld(Vec(0)).eq(Vec(0), 1.e-6) ||
        !detail->indexToWorld(Vec(1)).eq(Vec(.1), 1.e-6))
        throw std::runtime_error("Unexpected cloud2 grid transform");
    const auto box = detail->evalActiveVoxelBoundingBox();
    Grid::Ptr wide;
    if (std::string(argv[4]) == "rebuild")
    {
        std::cout << "Extending coarse cloud SDF..." << std::endl;
        // Keep the full-resolution detail tree alive. The pointer overload
        // of MultiResGrid steals it, unlike the const-reference overload.
        openvdb::tools::MultiResGrid<openvdb::FloatTree> levels(2, *detail);
        const int sweeps = std::stoi(argv[5]);
        wide = openvdb::tools::dilateSdf(*levels.grid(1), 100, openvdb::tools::NN_FACE_EDGE_VERTEX, sweeps);
        wide = openvdb::tools::sdfToSdf(*wide, 0.f, std::min(10, sweeps));
        wide->setName("sdf");
        openvdb::io::File(argv[2]).write(openvdb::GridPtrVec{wide});
    }
    else wide = load(argv[2], "sdf");

    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[3], std::ios::binary);
    FileHeader f;
    f.objectCount = 1;
    write(out, f);
    ObjectHeader h = {};
    h.origin[0] = -2.5f;
    h.origin[2] = -1.5f;
    h.voxelWidth = .01f;
    h.minEll = .1f;
    h.maxEll = 1.f;
    h.roughness = 1.f;
    constexpr uint32_t nx = 501, ny = 301, nz = 301;
    for (int i = 0; i < 3; ++i)
    {
        h.size[0][i] = (i == 0) ? nx : ny;
        h.size[1][i] = h.size[2][i] = (i == 1) ? ny : 1;
        h.color[i] = .7f;
    }
    write(out, h);
    std::cout << "Baking 501 x 301 x 301 samples..." << std::endl;
    for (uint32_t first = 0; first < nz; first += kSlabDepth)
    {
        const uint32_t rows = ny * std::min(kSlabDepth, nz - first);
        std::vector<Imath::half> values(size_t(nx) * rows);
        tbb::parallel_for(tbb::blocked_range<uint32_t>(0, rows, 8), [&](const auto& range)
        {
            auto fine = detail->getConstUnsafeAccessor();
            auto coarse = wide->getConstUnsafeAccessor();
            for (uint32_t r = range.begin(); r < range.end(); ++r)
            for (uint32_t x = 0; x < nx; ++x)
            {
                Coord p(int(x) - 250, int(r % ny) - 100, int(first + r / ny) - 150);
                // Bounded-GPIS clamps the coarse coordinates to the original
                // active bounds before testing the fine grid's occupancy.
                for (int a = 0; a < 3; ++a)
                    p[a] = std::clamp(p[a], 2 * (box.min()[a] + 2), 2 * (box.max()[a] - 2));
                float d;
                if (!fine.probeValue(p, d))
                    d = openvdb::tools::QuadraticSampler::sample(coarse, p.asVec3d() * .5);
                const float v = .1f * d;
                if (!std::isfinite(v) || std::abs(v) > 65504.f) throw std::runtime_error("Invalid distance");
                values[size_t(r) * nx + x] = Imath::half(v);
            }
        });
        slab(out, values);
    }
    // ProceduralNoise::BottomTop interpolates log(value + 1) along world y.
    for (int j = 0; j < 2; ++j)
    {
        const double low = j ? .1 : .03, high = j ? 1. : .1;
        std::vector<float> v(ny);
        for (uint32_t y = 0; y < ny; ++y)
        {
            double t = std::clamp((y * .01 - 1.) * (j ? 2. : 1.), 0., 1.);
            v[y] = float(std::expm1((1. - t) * std::log1p(low) + t * std::log1p(high)));
        }
        slab(out, v);
    }
    out.close();
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return 1;
}
