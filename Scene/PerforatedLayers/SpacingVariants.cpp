// Validation only. Change the lattice spacing while keeping the fitted L1 field fixed.
#include <openvdb/openvdb.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

int main(int argc, char** argv) try
{
    if (argc != 3) throw std::runtime_error("Usage: SpacingVariants input.vdb outputFolder");
    openvdb::initialize();
    openvdb::io::File source(argv[1]);
    source.open();
    auto grids = source.getGrids();
    auto metadata = source.getMetadata();
    auto grid = [&](const std::string& name) {
        openvdb::GridBase::Ptr result;
        for (const auto& g : *grids)
            if (g->getName() == name)
            {
                if (result) throw std::runtime_error("Duplicate grid: " + name);
                result = g;
            }
        if (!result) throw std::runtime_error("Missing grid: " + name);
        return result;
    };
    auto sdf = openvdb::gridPtrCast<openvdb::FloatGrid>(grid("sdf"));
    auto mean = openvdb::gridPtrCast<openvdb::FloatGrid>(grid("mean_L1"));
    if (!sdf || !mean || sdf->metaValue<int32_t>("gpis.lodVersion") != 1 ||
        mean->metaValue<int32_t>("gpis.spatialVersion") != 1 || (*mean)["gpis.acfVersion"])
        throw std::runtime_error("Expected a single-scale directional mesh GPIS.");

    const float storedMin = sdf->metaValue<float>("gpis.minEll");
    const float storedMax = sdf->metaValue<float>("gpis.maxEll");
    const float original = sdf->metaValue<float>("gpis.latticeSpacing");
    const float ratio = (*sdf)["gpis.latticeSpacingInEll"] ? sdf->metaValue<float>("gpis.latticeSpacingInEll") : .5f;
    if (!(storedMin > 0.f && storedMax >= storedMin && std::isfinite(storedMax) &&
          original > 0.f && std::isfinite(original) && ratio > 0.f && std::isfinite(ratio)))
        throw std::runtime_error("Invalid GPIS lattice metadata.");

    const auto box = mean->evalActiveVoxelBoundingBox();
    if (!mean->activeVoxelCount() || mean->activeVoxelCount() != box.volume())
        throw std::runtime_error("Expected a dense L1 mean field.");
    auto precision = [&](const std::string& name) {
        auto g = openvdb::gridPtrCast<openvdb::Vec3SGrid>(grid(name));
        if (!g || g->transform() != mean->transform() || g->evalActiveVoxelBoundingBox() != box ||
            g->activeVoxelCount() != box.volume())
            throw std::runtime_error("Invalid L1 precision grid: " + name);
        return g;
    };
    auto diag = precision("precision_diag_L1"), off = precision("precision_off_L1");
    float maxPrecision = 0.f;
    for (auto it = off->cbeginValueOn(); it; ++it)
        for (int axis = 0; axis < 3; ++axis)
            if ((*it)[axis] != 0.f) throw std::runtime_error("Expected diagonal L1 precision matrices.");
    for (auto it = diag->cbeginValueOn(); it; ++it)
        for (int axis = 0; axis < 3; ++axis)
        {
            const float p = (*it)[axis];
            if (!(p > 0.f && std::isfinite(p))) throw std::runtime_error("Invalid L1 diagonal precision.");
            maxPrecision = std::max(maxPrecision, p);
        }
    const float actualMin = 1.f / std::sqrt(maxPrecision);

    // MountainGPISVolume computes the world step from the ratio and the original minEll.
    const fs::path folder(argv[2]);
    fs::create_directories(folder);
    std::map<std::string, float> ratios;
    ratios["proxy"] = .012f / storedMin; // World step in visibility-fit/fit_joint.py.
    for (int percent : {25, 50, 75, 100})
    {
        const float fraction = float(percent) / 100.f;
        ratios["stored" + std::to_string(percent)] = fraction;
        ratios["actual" + std::to_string(percent)] = fraction * actualMin / storedMin;
    }
    for (int percent : {125, 150, 200, 300})
        ratios["actual" + std::to_string(percent)] = (float(percent) / 100.f) * actualMin / storedMin;
    auto checkNew = [&](const fs::path& path) {
        if (fs::exists(path)) throw std::runtime_error("Refusing to overwrite " + path.string());
    };
    checkNew(folder / "spacing.json");
    for (const auto& [name, r] : ratios)
    {
        checkNew(folder / (name + ".vdb"));
        if (!(r * storedMin > 0.f && std::isfinite(r * storedMin))) throw std::runtime_error("Invalid derived step.");
    }
    for (const auto& [name, r] : ratios)
    {
        sdf->insertMeta("gpis.latticeSpacingInEll", openvdb::FloatMetadata(r));
        sdf->insertMeta("gpis.latticeSpacing", openvdb::FloatMetadata(r * storedMin));
        openvdb::io::File output((folder / (name + ".vdb")).string());
        output.write(*grids, *metadata);
        output.close();
    }
    std::ofstream json;
    json.exceptions(std::ios::badbit | std::ios::failbit);
    json.open(folder / "spacing.json");
    json << std::setprecision(std::numeric_limits<float>::max_digits10)
         << "{\n  \"stored_min\": " << storedMin << ",\n  \"actual_min\": " << actualMin
         << ",\n  \"stored_max\": " << storedMax << ",\n  \"original_spacing\": " << original
         << ",\n  \"original_ratio\": " << ratio << ",\n  \"original_render_spacing\": " << ratio * storedMin
         << ",\n  \"steps\": {";
    const char* separator = "\n";
    for (const auto& [name, r] : ratios)
    {
        json << separator << "    \"" << name << "\": " << r * storedMin;
        separator = ",\n";
    }
    json << "\n  }\n}\n";
    json.close();
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
