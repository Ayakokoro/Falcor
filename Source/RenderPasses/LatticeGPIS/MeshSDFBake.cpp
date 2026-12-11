#include "MeshSDFBake.h"
#include "MeshDistanceField.h"
#include "VDBAssetWriter.h"
#include "Core/Error.h"
#include "Core/Platform/OS.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <tbb/parallel_for.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/tools/Dense.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace MeshSDF
{
float bake(const std::filesystem::path& meshPath, const std::filesystem::path& output, int n, double paddingFraction)
{
    FALCOR_CHECK(n >= 2, "SDF resolution must be at least 2 samples per axis.");
    const uint64_t plane = uint64_t(n) * n;
    FALCOR_CHECK(plane <= std::numeric_limits<size_t>::max() / sizeof(float) / n, "SDF sample count exceeds addressable memory.");
    FALCOR_CHECK(std::isfinite(paddingFraction) && paddingFraction >= 0., "SDF padding must be finite and nonnegative.");
    FALCOR_CHECK(Falcor::hasExtension(output, "vdb"), "Expected an OpenVDB output file (.vdb).");
    FALCOR_CHECK(!std::filesystem::exists(output) ||
                 (std::filesystem::is_regular_file(output) && !std::filesystem::equivalent(meshPath, output)),
                 "SDF output must be a file separate from the input mesh.");

    const MeshDistanceField mesh(meshPath);
    const auto bounds = mesh.getBounds();
    const openvdb::Vec3d lower(bounds.minPoint.x, bounds.minPoint.y, bounds.minPoint.z);
    const openvdb::Vec3d upper(bounds.maxPoint.x, bounds.maxPoint.y, bounds.maxPoint.z);
    const auto extent = upper - lower;
    const double side = std::max({extent.x(), extent.y(), extent.z()}) * (1. + 2. * paddingFraction);
    const float h = float(side / (n - 1));
    // A positive background strictly larger than any distance inside this cube keeps
    // all N^3 samples active in OpenVDB, including zeros and the complete interior.
    const float background = float(2. * side);
    FALCOR_CHECK(h > 0.f && std::isfinite(h) && std::isfinite(background), "SDF domain is degenerate or too large.");
    const auto corner = (lower + upper) * 0.5 - openvdb::Vec3d(side * 0.5);
    const Falcor::float3 origin(float(corner.x()), float(corner.y()), float(corner.z()));
    for (int axis = 0; axis < 3; ++axis)
    {
        const float end = origin[axis] + float(n - 1) * h;
        const float maxCoord = std::max(std::abs(origin[axis]), std::abs(end));
        FALCOR_CHECK(std::isfinite(maxCoord) && std::nextafter(maxCoord, std::numeric_limits<float>::infinity()) - maxCoord <= h,
                     "SDF grid exceeds float coordinate precision. Recenter the mesh or reduce the resolution.");
    }

    openvdb::initialize();
    auto grid = openvdb::FloatGrid::create(background);
    grid->setName("sdf");
    grid->setGridClass(openvdb::GRID_LEVEL_SET);
    auto transform = openvdb::math::Transform::createLinearTransform(double(h));
    transform->postTranslate(openvdb::Vec3d(origin.x, origin.y, origin.z));
    grid->setTransform(transform);

    // Keep only one leaf-depth slab of temporary floats alongside the output tree.
    constexpr int slabDepth = openvdb::FloatTree::LeafNodeType::DIM;
    for (int z = 0; z < n; z += slabDepth)
    {
        const int depth = std::min(n - z, slabDepth);
        const openvdb::CoordBBox box(openvdb::Coord(0, 0, z), openvdb::Coord(n - 1, n - 1, z + depth - 1));
        openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> slab(box);
        float* values = slab.data();
        tbb::parallel_for(size_t(0), size_t(n) * depth, [&](size_t row) {
            const int y = int(row % n), zi = z + int(row / n);
            mesh.sampleRow(Falcor::float3(origin.x, origin.y + y * h, origin.z + zi * h), h, n, values + row * n);
        });
        openvdb::tools::copyFromDense(slab, *grid, 0.f);
    }
    GPIS::writeVDBAsset(output, {grid});
    return h;
}
}
