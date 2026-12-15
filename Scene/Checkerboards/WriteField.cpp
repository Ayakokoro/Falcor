// Pack the fitted checkerboard nodes and cell albedos for LatticeGPIS.
#include "../../Source/RenderPasses/LatticeGPIS/VDBAssetWriter.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Grid = openvdb::FloatGrid;
using ColorGrid = openvdb::Vec3SGrid;
using Coord = openvdb::Coord;

// The NumPy inputs are little-endian float32 [z,y,x] or [z,y,x,3].
template<typename Put>
void readVolume(const fs::path& path, int n, int channels, Put put)
{
    if (fs::file_size(path) != size_t(n) * n * n * channels * sizeof(float))
        throw std::runtime_error("Unexpected array size in " + path.string());
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<float> row(size_t(n) * channels);
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
        {
            file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            for (int x = 0; x < n; ++x)
                put(Coord(x, y, z), row.data() + x * channels);
        }
}

double number(const std::string& text)
{
    size_t end;
    const double value = std::stod(text, &end);
    if (end != text.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid number " + text);
    return value;
}

int main(int argc, char** argv) try
{
    if (argc != 8)
        throw std::invalid_argument("Usage: WriteField <input-dir> <out.vdb> <nodes> <h> <originX> <originY> <originZ>");
    const fs::path folder(argv[1]), output(argv[2]);
    const double count = number(argv[3]), h = number(argv[4]);
    const openvdb::Vec3d origin(number(argv[5]), number(argv[6]), number(argv[7]));
    // SdfField hashes every supplied material cell with a 32-bit address.
    if (output.extension() != ".vdb" || count != std::floor(count) || count < 2 || count > 813)
        throw std::invalid_argument("Expected a .vdb output and 2 to 813 nodes per axis");
    const int n = int(count);
    const float ell = float(.32 * h);
    if (!(.5f * ell > 0.f) || !std::isfinite(float(h))) throw std::invalid_argument("Invalid voxel size");
    openvdb::initialize();

    auto nodes = openvdb::math::Transform::createLinearTransform(h);
    nodes->postTranslate(origin);
    auto scalar = [&](const std::string& name, float background)
    {
        auto grid = Grid::create(background);
        grid->setName(name + "_L1");
        grid->setTransform(nodes);
        auto access = grid->getAccessor();
        readVolume(folder / (name + ".f32"), n, 1, [&](const Coord& p, const float* value) {
            if (!std::isfinite(*value) || (name == "sigma" && *value < 0.f))
                throw std::runtime_error("Invalid sample in " + name + ".f32");
            access.setValueOn(p, *value);
        });
        grid->tree().prune();
        return grid;
    };
    auto mean = scalar("mean", float(h)), sigma = scalar("sigma", 0.f);
    auto length = Grid::create(ell);
    length->setName("ell_L1");
    length->setTransform(nodes);
    length->fill(openvdb::CoordBBox(Coord(0), Coord(n-1)), ell, true);

    // Share the fitted mean with the deterministic level to isolate the noise.
    auto sdf = mean->copyGrid();
    sdf->setName("sdf");
    sdf->insertMeta("gpis.lodVersion", openvdb::Int32Metadata(1));
    sdf->insertMeta("gpis.fineSigma", openvdb::FloatMetadata(0.f));
    for (const char* key : {"gpis.fineEll", "gpis.minEll", "gpis.maxEll"})
        sdf->insertMeta(key, openvdb::FloatMetadata(ell));
    sdf->insertMeta("gpis.latticeSpacing", openvdb::FloatMetadata(.5f * ell));
    sdf->insertMeta("gpis.latticeSpacingInEll", openvdb::FloatMetadata(.5f));
    sdf->insertMeta("gpis.kernelRadiusInEll", openvdb::FloatMetadata(3.f));
    openvdb::GridPtrVec grids{sdf, mean, sigma, length};
    if (fs::exists(folder / "phase.f32"))
    {
        // Radians on the same node grid. Interpolate the angle before sin/cos.
        auto phase = scalar("phase", 0.f);
        mean->insertMeta("gpis.signedPhaseVersion", openvdb::Int32Metadata(1));
        grids.push_back(phase);
    }

    auto cells = openvdb::math::Transform::createLinearTransform(h);
    cells->postTranslate(origin + openvdb::Vec3d(.5 * h));
    auto color = ColorGrid::create(), intercept = ColorGrid::create(), zero = ColorGrid::create();
    for (auto& g : {color, intercept, zero}) g->setTransform(cells);
    color->insertMeta("material_version", openvdb::Int32Metadata(1));
    color->insertMeta("material_resolution", openvdb::Int32Metadata(n-1));
    color->insertMeta("material_layer_axis", openvdb::Int32Metadata(-1));
    auto rgb = color->getAccessor(), base = intercept->getAccessor(), slopes = zero->getAccessor();
    readVolume(folder / "albedo.f32", n-1, 3, [&](const Coord& p, const float* value) {
        openvdb::Vec3s logits;
        for (int i = 0; i < 3; ++i)
        {
            if (!(value[i] >= 0.f && value[i] <= 1.f)) throw std::runtime_error("Invalid linear RGB in albedo.f32");
            const float a = std::clamp(value[i], 1.e-6f, 1.f - 1.e-6f);
            logits[i] = std::log(a / (1.f - a));
        }
        // Preserve saturated channels exactly in mean mode. Keep all six grids
        // on the same cell topology, including cells with zero albedo.
        rgb.setValueOn(p, openvdb::Vec3s(value[0], value[1], value[2]));
        base.setValueOn(p, logits);
        slopes.setValueOn(p, openvdb::Vec3s(0.f));
    });
    for (const std::string suffix : {"", "_L1"})
        for (const std::string name : {"mat_albedo", "mat_u0", "mat_c", "mat_bx", "mat_by", "mat_bz"})
        {
            auto grid = (name == "mat_albedo" ? color : name == "mat_u0" ? intercept : zero)->copyGrid();
            grid->setName(name + suffix);
            grids.push_back(grid);
        }
    GPIS::writeVDBAsset(output, grids);
    std::cout << output << ", " << n << "^3 nodes, h=" << h << ", ell=" << ell << std::endl;
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return 1;
}
