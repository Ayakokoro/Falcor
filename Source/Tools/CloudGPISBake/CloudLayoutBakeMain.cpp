#include "DensityGridUtils.h"
#include "VDBAssetWriter.h"
#include <nlohmann/json.hpp>
#include <openvdb/tools/Dense.h>
#include <openvdb/tools/Interpolation.h>
#include <tbb/parallel_for.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
using V3 = openvdb::Vec3d;
using Coord = openvdb::Coord;
using Json = nlohmann::json;

V3 vector3(const Json& value)
{
    if (!value.is_array() || value.size() != 3) throw std::invalid_argument("Expected an XYZ triplet.");
    const auto a = value.get<std::array<double, 3>>();
    for (double v : a)
        if (!std::isfinite(v)) throw std::invalid_argument("Expected finite coordinates.");
    return V3(a[0], a[1], a[2]);
}

struct Instance
{
    V3 center, size;
    double cosine, sine, strength;
};

// Low-pass the composite before a coarser clipmap samples it. Include the
// inactive halo so the edge can fade into vacuum. Outside the layout rho=0.
void filterDensity(std::vector<float>& density, Coord dims, double sigma)
{
    if (sigma == 0.) return;
    if (!(sigma > 0. && sigma <= 32.)) throw std::invalid_argument("Filter sigma must be within 0 to 32 layout voxels.");
    const int radius = int(std::ceil(3. * sigma));
    std::vector<float> weights(radius + 1, 1.f);
    double sum = 1.;
    for (int i = 1; i <= radius; ++i)
    {
        weights[i] = float(std::exp(-.5 * (i / sigma) * (i / sigma)));
        sum += 2. * weights[i];
    }
    for (auto& weight : weights) weight /= float(sum);
    std::vector<float> tmp(density.size());
    for (int axis = 0; axis < 3; ++axis)
    {
        const int stride = axis == 0 ? 1 : (axis == 1 ? dims.x() : dims.x() * dims.y());
        tbb::parallel_for(0, dims.z(), [&](int z)
        {
            for (int y = 0; y < dims.y(); ++y)
            {
                const int row = (z * dims.y() + y) * dims.x();
                for (int x = 0; x < dims.x(); ++x)
                {
                    const int pos = axis == 0 ? x : (axis == 1 ? y : z);
                    const int begin = -std::min(radius, pos);
                    const int end = std::min(radius, dims[axis] - 1 - pos);
                    float rho = 0.f;
                    for (int i = begin; i <= end; ++i)
                        rho += weights[std::abs(i)] * density[row + x + stride * i];
                    tmp[row + x] = rho;
                }
            }
        });
        density.swap(tmp);
    }
}
}

// Arrange copies of a fog density in a single Y-up world grid, allowing the
// existing unified clipmap to sample the entire bank with one VDB lookup.
int main(int argc, char** argv)
{
    try
    {
        if (argc != 4) throw std::invalid_argument("Usage: CloudLayoutBake source.vdb layout.json output.vdb");
        namespace fs = std::filesystem;
        if (fs::exists(argv[3]) && (fs::equivalent(argv[1], argv[3]) || fs::equivalent(argv[2], argv[3])))
            throw std::invalid_argument("Use a separate output VDB.");
        std::ifstream file(argv[2]);
        if (!file) throw std::invalid_argument("Cannot open the cloud layout file.");
        const Json layout = Json::parse(file);
        if (!layout.at("clouds").is_array() || layout.at("clouds").empty())
            throw std::invalid_argument("Expected at least one instance in the clouds array.");
        auto source = GPISDensity::readFloatGrid(argv[1], layout.value("grid", "density"));
        if (!(GPISDensity::validateDensity(*source) > 0.f)) throw std::invalid_argument("Empty source density.");
        const auto box = source->evalActiveVoxelBoundingBox();
        // Each size covers the active index bounds and their interpolation halo.
        // The source grid's original transform does not affect placement.
        const V3 sourceMid = .5 * (box.min().asVec3d() + box.max().asVec3d());
        const V3 sourceSpan = box.dim().asVec3d() + V3(1.);
        const V3 origin = vector3(layout.at("min"));
        const V3 span = vector3(layout.at("max")) - origin;
        const double spacing = layout.at("spacing").get<double>();
        if (!(std::isfinite(spacing) && spacing > 0.)) throw std::invalid_argument("Invalid voxel width.");
        Coord dims;
        int64_t nodes = 1;
        for (int axis = 0; axis < 3; ++axis)
        {
            const double count = std::ceil(span[axis] / spacing) + 1.;
            if (!(count >= 2. && count <= INT32_MAX / nodes)) throw std::invalid_argument("Invalid layout dimensions.");
            dims[axis] = int(count);
            nodes *= dims[axis];
        }

        std::vector<Instance> instances;
        for (const auto& item : layout.at("clouds"))
        {
            // A positive 90 degree yaw takes local +X to world +Z.
            const double angle = item.at("yaw").get<double>() * std::acos(-1.) / 180.;
            const double strength = item.value("strength", 1.);
            const V3 size = vector3(item.at("size"));
            if (!(size.x() > 0. && size.y() > 0. && size.z() > 0. && std::isfinite(angle) &&
                  strength > 0. && strength <= 1.))
                throw std::invalid_argument("Invalid cloud size, yaw or strength.");
            instances.push_back({vector3(item.at("center")), size, std::cos(angle), std::sin(angle), strength});
        }
        std::vector<float> data(size_t(nodes), 0.f);
        tbb::parallel_for(0, dims.z(), [&](int z)
        {
            openvdb::tree::ValueAccessor<const openvdb::FloatTree, false> access(source->constTree());
            const double worldZ = origin.z() + z * spacing;
            for (const auto& cloud : instances)
            {
                const double dz = worldZ - cloud.center.z();
                const double width = std::abs(cloud.cosine) * cloud.size.x() + std::abs(cloud.sine) * cloud.size.z();
                const double depth = std::abs(cloud.sine) * cloud.size.x() + std::abs(cloud.cosine) * cloud.size.z();
                if (std::abs(dz) > .5 * depth) continue;
                const int begin = int(std::clamp((cloud.center.x() - .5 * width - origin.x()) / spacing, 0., double(dims.x())));
                const int end = int(std::clamp((cloud.center.x() + .5 * width - origin.x()) / spacing + 1., 0., double(dims.x())));
                for (int y = 0; y < dims.y(); ++y)
                {
                    const double v = (origin.y() + y * spacing - cloud.center.y()) / cloud.size.y();
                    if (std::abs(v) > .5) continue;
                    auto row = data.data() + dims.x() * (y + dims.y() * z);
                    for (int x = begin; x < end; ++x)
                    {
                        const double dx = origin.x() + x * spacing - cloud.center.x();
                        const double u = (cloud.cosine * dx + cloud.sine * dz) / cloud.size.x();
                        const double w = (cloud.cosine * dz - cloud.sine * dx) / cloud.size.z();
                        if (std::abs(u) > .5 || std::abs(w) > .5) continue;
                        const V3 index = sourceMid + V3(u, v, w) * sourceSpan;
                        const float rho = openvdb::tools::BoxSampler::sample(access, index);
                        row[x] = std::max(row[x], float(cloud.strength * rho));
                    }
                }
            }
        });
        filterDensity(data, dims, layout.value("filterSigma", 0.) / spacing);
        auto out = openvdb::FloatGrid::create(0.f);
        auto transform = openvdb::math::Transform::createLinearTransform(spacing);
        transform->postTranslate(origin);
        out->setTransform(transform);
        out->setName("density");
        out->setGridClass(openvdb::GRID_FOG_VOLUME);
        openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(
            openvdb::CoordBBox(Coord(0), dims.offsetBy(-1, -1, -1)), data.data());
        openvdb::tools::copyFromDense(dense, *out, 0.f);
        if (out->empty()) throw std::runtime_error("The layout contains no cloud inside the grid.");
        if (layout.contains("credit")) out->insertMeta("credit", openvdb::StringMetadata(layout.at("credit").get<std::string>()));
        GPIS::writeVDBAsset(argv[3], {out});
        std::cout << argv[3] << "  " << instances.size() << " instances, " << dims << ", " << out->activeVoxelCount()
                  << " active nodes\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
