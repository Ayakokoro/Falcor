#include "MeshSDFBake.h"
#include "MeshDistanceField.h"
#include "MeshGPISLOD.h"
#include "MeshSpatialFit.h"
#include "MeshMaterialBake.h"
#include "VDBAssetWriter.h"
#include "Core/Error.h"
#include "Core/Platform/OS.h"
#include <algorithm>
#include <cmath>
#include <fstream>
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
std::map<std::string, double> readAcfStats(const std::filesystem::path& path)
{
    openvdb::initialize();
    openvdb::io::File file(path.string());
    file.open();
    const auto mean = file.readGridMetadata("mean_L1");
    FALCOR_CHECK(mean && (*mean)["gpis.acfVersion"] && mean->metaValue<int32_t>("gpis.acfVersion") == 1,
                 "Expected a mesh with a fitted multiscale ACF in '{}'.", path);
    std::map<std::string, double> result;
    const auto fine = file.readGridMetadata("sdf");
    result["Spacing"] = fine->metaValue<float>("gpis.latticeSpacing");
    // Original v1 assets predate the selectable upper bound.
    result["SplitLimit"] = (*mean)["gpis.acfSplitLimit"] ? mean->metaValue<float>("gpis.acfSplitLimit") : kLegacyAcfSplit;
    result["ExtendedNodes"] = (*mean)["gpis.acfExtendedNodes"] ? double(mean->metaValue<int64_t>("gpis.acfExtendedNodes")) : 0.;
    if ((*mean)["gpis.acfRangeCells"])
    {
        result["RangeCells"] = mean->metaValue<int32_t>("gpis.acfRangeCells");
        result["ChangedNodes"] = double(mean->metaValue<int64_t>("gpis.acfChangedNodes"));
        for (const std::string prefix : {"Voxel", "Surface"})
        {
            for (const std::string key : {"Pairs", "ValidationPairs"})
                result[prefix + key] = double(mean->metaValue<int64_t>("gpis.acf" + prefix + key));
            for (const std::string key : {"MaxDistance", "LocalRMSE", "LongRMSE", "ValidationLocalRMSE", "ValidationLongRMSE"})
                result[prefix + key] = mean->metaValue<float>("gpis.acf" + prefix + key);
        }
    }
    for (const std::string key : {"Nodes", "SplitNodes", "ValidationPairs"})
        result[key] = double(mean->metaValue<int64_t>("gpis.acf" + key));
    for (const std::string key : {"SingleRMSE", "MultiRMSE", "ValidationSingleRMSE", "ValidationMultiRMSE", "MeanSplit", "MaxSplit"})
        result[key] = mean->metaValue<float>("gpis.acf" + key);
    return result;
}

namespace
{
void appendMaterial(openvdb::GridPtrVec& grids, const MeshDistanceField& mesh, const openvdb::FloatGrid& mean,
                    const MaterialOptions& material, int resolution, int layerAxis, const std::string& suffix)
{
    auto coefficients = MeshMaterial::bake(mesh, mean, resolution, material.samplesPerCell, material.albedo, layerAxis, material.noise,
                                           material.roughnessMap, material.metallicMap);
    for (auto& grid : coefficients)
    {
        if (!suffix.empty()) grid->setName(grid->getName() + suffix);
        grids.push_back(std::move(grid));
    }
}
}

float bake(const std::filesystem::path& meshPath, const std::filesystem::path& output, int n, double paddingFraction,
           const BakeOptions& options)
{
    const auto& material = options.material;
    FALCOR_CHECK(n >= 2, "SDF resolution must be at least 2 samples per axis.");
    if (options.lod)
    {
        FALCOR_CHECK(n >= 3, "Fitting two distinct SDF levels requires at least three fine nodes per axis.");
        if (auto target = options.lod->coarseResolution)
            FALCOR_CHECK(*target >= 2 && *target < n, "Coarse SDF resolution must be in [2, fine resolution).");
        if (auto target = options.lod->coarseMaterialResolution)
            FALCOR_CHECK(material && *target > 0, "A coarse material resolution requires material baking and a positive cell count.");
        FALCOR_CHECK(std::isfinite(options.lod->fineAmplitude) && options.lod->fineAmplitude >= 0.f,
                     "Fine GP amplitude must be finite and nonnegative.");
        if (auto ell = options.lod->fineCorrelationLength)
            FALCOR_CHECK(std::isfinite(*ell) && *ell > 0.f, "Fine GP correlation length must be positive and finite.");
        const auto& mode = options.lod->momentFit;
        FALCOR_CHECK(mode == "none" || mode == "gradient" || mode == "surface", "Expected moment_fit none, gradient or surface.");
        FALCOR_CHECK(!options.lod->multiscaleACF || mode != "none", "Multiscale ACF requires moment_fit='gradient' or 'surface'.");
        const int range = options.lod->acfRangeCells;
        FALCOR_CHECK(range == 0 || (options.lod->multiscaleACF && range >= 2 && range <= 64),
                     "acf_range_cells must be zero or 2..64 with multiscale_acf enabled.");
        const float limit = options.lod->acfSplitLimit;
        FALCOR_CHECK(limit >= 0.f && limit <= kMaxAcfSplit && (options.lod->multiscaleACF || limit == kMaxAcfSplit),
                     "acf_split_limit must be in [0, 0.99] and requires multiscale_acf.");
    }
    const uint64_t plane = uint64_t(n) * n;
    FALCOR_CHECK(plane <= std::numeric_limits<size_t>::max() / sizeof(float) / n, "SDF sample count exceeds addressable memory.");
    FALCOR_CHECK(std::isfinite(paddingFraction) && paddingFraction >= 0., "SDF padding must be finite and nonnegative.");
    if (options.jointSamples)
    {
        FALCOR_CHECK(material && !options.lod && !material->noise && material->roughnessMap.empty() &&
                     material->metallicMap.empty() && material->layerAxis == "none" && Falcor::hasExtension(output, "jsm"),
                     "Joint sample export requires albedo and a .jsm output. Fit the LODs with scripts/JointGPIS.py.");
    }
    else FALCOR_CHECK(Falcor::hasExtension(output, "vdb"), "Expected an OpenVDB output file (.vdb).");
    FALCOR_CHECK(!std::filesystem::exists(output) ||
                 (std::filesystem::is_regular_file(output) && !std::filesystem::equivalent(meshPath, output)),
                 "SDF output must be a file separate from the input mesh.");

    int materialResolution = n - 1;
    int layerAxis = -1;
    if (material)
    {
        FALCOR_CHECK(material->roughnessMap.empty() == material->metallicMap.empty(), "Specify both roughness and metallic maps.");
        if (!material->roughnessMap.empty())
            FALCOR_CHECK(std::filesystem::is_regular_file(material->roughnessMap) && std::filesystem::is_regular_file(material->metallicMap),
                         "Roughness and metallic maps must be readable files.");
        materialResolution = material->resolution.value_or(n - 1);
        FALCOR_CHECK(materialResolution > 0 && material->samplesPerCell > 0, "Material resolution and sample count must be positive.");
        if (material->layerAxis == "x") layerAxis = 0;
        else if (material->layerAxis == "y") layerAxis = 1;
        else if (material->layerAxis == "z") layerAxis = 2;
        else if (material->layerAxis == "xyz") layerAxis = 3;
        else FALCOR_CHECK(material->layerAxis == "none", "Expected material layer axis x, y, z, xyz or none.");
    }
    const MeshDistanceField mesh(meshPath, material.has_value());
    if (material)
    {
        FALCOR_CHECK(mesh.hasTexCoords(), "Baking albedo requires UV coordinates on every triangle.");
        const auto& texture = material->albedo.empty() ? mesh.getBaseColorTexturePath() : material->albedo;
        FALCOR_CHECK(!texture.empty() && std::filesystem::is_regular_file(texture),
                     "Baking albedo requires one shared texture. Specify the mesh's base-color map or an albedo override.");
    }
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

    std::ofstream samples;
    if (options.jointSamples)
    {
        const auto& texture = material->albedo.empty() ? mesh.getBaseColorTexturePath() : material->albedo;
        FALCOR_CHECK(!std::filesystem::exists(output) || !std::filesystem::equivalent(output, texture),
                     "Joint sample output must be separate from the input texture.");
        samples.open(output, std::ios::binary);
        const float domain[] = {origin.x, origin.y, origin.z, h};
        const uint32_t size = uint32_t(n);
        samples.write("JSM1", 4).write(reinterpret_cast<const char*>(&size), sizeof(size))
               .write(reinterpret_cast<const char*>(domain), sizeof(domain));
        FALCOR_CHECK(samples.good(), "Cannot write '{}'.", output);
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
        if (options.jointSamples)
        {
            samples.write(reinterpret_cast<const char*>(values), plane * depth * sizeof(float));
            FALCOR_CHECK(samples.good(), "Cannot write joint samples to '{}'.", output);
        }
        else openvdb::tools::copyFromDense(slab, *grid, 0.f);
    }
    if (options.jointSamples)
    {
        const auto& texture = material->albedo.empty() ? mesh.getBaseColorTexturePath() : material->albedo;
        MeshMaterial::writeJointSamples(samples, mesh, grid->indexToWorld(openvdb::Coord(0)),
            double(h) * (n - 1) / materialResolution, materialResolution, material->samplesPerCell, texture);
        samples.close();
        FALCOR_CHECK(samples.good(), "Cannot finish writing '{}'.", output);
        return h;
    }
    openvdb::GridPtrVec grids{grid};
    if (material)
        appendMaterial(grids, mesh, *grid, *material, materialResolution, layerAxis, "");
    if (options.lod)
    {
        const float sigma = options.lod->fineAmplitude;
        const float ell = options.lod->fineCorrelationLength.value_or(2.f * h);
        constexpr float spacingInEll = .5f, radiusInEll = 3.f;
        const int coarseNodes = options.lod->coarseResolution.value_or(n / 2 + 1);
        auto coarse = MeshGPISLOD::fit(*grid, sigma, ell, spacingInEll, radiusInEll, options.lod->coarseResolution.value_or(0));
        float minEll = ell, maxEll = ell;
        const auto& mode = options.lod->momentFit;
        if (options.lod->spatialFit || mode != "none")
        {
            auto spatial = mode == "none" ? MeshSpatial::fit(*grid, coarse, sigma, ell)
                                          : MeshSpatial::fitMoments(mesh, coarse, h, sigma, ell,
                                                material ? material->samplesPerCell : 128, mode == "surface");
            coarse.mean->insertMeta("gpis.spatialVersion", openvdb::Int32Metadata(1));
            grids.insert(grids.end(), {spatial.precisionDiag, spatial.precisionOff});
            minEll = spatial.minEll;
            maxEll = spatial.maxEll;
            if (options.lod->multiscaleACF)
            {
                grids.push_back(MeshSpatial::fitMultiscale(*grid, coarse, spatial, sigma, ell,
                                                            options.lod->acfRangeCells, options.lod->acfSplitLimit));
                coarse.mean->insertMeta("gpis.acfVersion", openvdb::Int32Metadata(1));
                // Bound independently interpolated Q and beta throughout each cell, including
                // between nodes. Both components share the shortest-length world lattice.
                const float split = coarse.mean->metaValue<float>("gpis.acfMaxSplit");
                minEll /= std::sqrt(1.f + 2.5f * split);
                maxEll /= std::sqrt(1.f - split);
            }
        }
        else
            for (auto it = coarse.ell->cbeginValueOn(); it; ++it)
            {
                minEll = std::min(minEll, *it);
                maxEll = std::max(maxEll, *it);
            }
        const float spacing = spacingInEll * minEll;
        FALCOR_CHECK(std::isfinite(spacing) && spacing > 0.f && std::isfinite(maxEll) &&
                     (std::sqrt(3.) * side + radiusInEll * maxEll) / spacing < 8388608.,
                     "Kernel support exceeds single-precision lattice coordinates.");
        grid->insertMeta("gpis.lodVersion", openvdb::Int32Metadata(1));
        grid->insertMeta("gpis.fineSigma", openvdb::FloatMetadata(sigma));
        grid->insertMeta("gpis.fineEll", openvdb::FloatMetadata(ell));
        grid->insertMeta("gpis.latticeSpacing", openvdb::FloatMetadata(spacing));
        grid->insertMeta("gpis.kernelRadiusInEll", openvdb::FloatMetadata(radiusInEll));
        grid->insertMeta("gpis.minEll", openvdb::FloatMetadata(minEll));
        grid->insertMeta("gpis.maxEll", openvdb::FloatMetadata(maxEll));
        grids.insert(grids.end(), {coarse.mean, coarse.sigma, coarse.ell});
        if (material)
        {
            // Fit to the coarse mean itself: both value and gradient residuals change with LOD.
            // Preserve the original two-level material layout for the usual half-resolution bake.
            const int scaled = coarseNodes == n / 2 + 1 ? (materialResolution - 1) / 2 + 1 :
                std::max(1, int(std::lround(double(materialResolution) * (coarseNodes - 1) / (n - 1))));
            const int coarseMaterialResolution = options.lod->coarseMaterialResolution.value_or(scaled);
            appendMaterial(grids, mesh, *coarse.mean, *material, coarseMaterialResolution, layerAxis, "_L1");
        }
    }
    GPIS::writeVDBAsset(output, grids);
    return h;
}

float bake(const std::filesystem::path& mesh, const std::filesystem::path& output, int n, double paddingFraction)
{
    return bake(mesh, output, n, paddingFraction, BakeOptions{});
}

float bake(const std::filesystem::path& mesh, const std::filesystem::path& output, int n, double paddingFraction,
           const MaterialOptions& material)
{
    return bake(mesh, output, n, paddingFraction, BakeOptions{material, std::nullopt});
}
}
