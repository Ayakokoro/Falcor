#include "SceneVoxelization.h"
#include "PbrtSceneLoader.h"
#if LSV_HAS_SLANG
#include "SlangBakeClip.h"
#include "SlangBakeProjection.h"
#endif
#include <charconv>
#include <iostream>
#include <string>
#include <string_view>
#include <chrono>
#include <thread>
#include <iomanip>
#include <limits>

namespace {

bool bakePbrtObjects(SceneVoxelization& baker, PbrtScene scene, const std::filesystem::path& output,
                     const std::filesystem::path& tmpDir) {
    namespace fs = std::filesystem;
    const auto gridDir = output.parent_path() / (output.stem().string() + "_grids");
    if (fs::exists(output) || !fs::create_directories(gridDir))
        throw std::runtime_error("Use a new output path for the PBRT manifest and its prototype grids.");

    size_t prototypeCount = 0, placementCount = 0;
    uint64_t localTriangles = 0, placedTriangles = 0;
    for (const auto& object : scene.objects) {
        if (object.shapes.empty() || object.placements.empty()) continue;
        ++prototypeCount;
        placementCount += object.placements.size();
        uint64_t triangleCount = 0;
        for (const auto& shape : object.shapes) triangleCount += scene.geometry.meshes[shape.meshID].triangles.size();
        localTriangles += triangleCount;
        placedTriangles += triangleCount * object.placements.size();
    }
    if (!prototypeCount) throw std::runtime_error("PBRT scene contains no placed triangle geometry.");
    std::cout << "  PBRT: " << prototypeCount << " prototypes, " << placementCount << " placements, "
              << localTriangles << " prototype triangles, " << placedTriangles << " placed triangles\n";

    std::vector<std::string> grids;
    std::vector<const PbrtObject*> placedObjects;
    for (auto& object : scene.objects) {
        if (object.shapes.empty() || object.placements.empty()) continue;
        const auto stem = "object_" + std::to_string(grids.size());
        const auto grid = gridDir / (stem + ".bin");
        InstancedScene local;
        local.materials = scene.geometry.materials;
        for (const auto& shape : object.shapes) {
            auto mesh = std::move(scene.geometry.meshes[shape.meshID]);
            mesh.meshID = static_cast<uint>(local.meshes.size());
            local.instances.push_back({mesh.meshID, shape.transform});
            local.meshes.push_back(std::move(mesh));
        }
        std::cout << "\n=== PBRT prototype " << grids.size() + 1 << "/" << prototypeCount << ": "
                  << object.name << " (" << object.placements.size() << " placements) ===\n";
        BakeTiming::Stage stage("Prepare prototype");
        baker.setTmpDir((tmpDir / stem).string());
        if (!baker.processDisk(local, grid.string(), stage)) return false;
        grids.push_back((gridDir.filename() / grid.filename()).generic_string());
        placedObjects.push_back(&object);
    }

    const fs::path pending = output.string() + ".tmp";
    std::ofstream manifest(pending);
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << std::setprecision(std::numeric_limits<float>::max_digits10);
    manifest << "{\n  \"prototypes\": [";
    for (size_t i = 0; i < grids.size(); ++i)
        manifest << (i ? "," : "") << "\n    {\"file\": " << std::quoted(grids[i]) << "}";
    manifest << "\n  ],\n  \"instances\": [";
    bool first = true;
    for (size_t i = 0; i < placedObjects.size(); ++i) {
        for (const auto& transform : placedObjects[i]->placements) {
            if (!first) manifest << ",";
            first = false;
            manifest << "\n    {\"prototype\": " << i << ", \"transform\": [";
            for (int j = 0; j < 16; ++j)
                manifest << (j ? ", " : "") << transform[j / 4][j % 4];
            manifest << "]}";
        }
    }
    manifest << "\n  ]\n}\n";
    manifest.close();
    fs::rename(pending, output);
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    std::string inputPath;
    std::string outputPath;
    uint32_t resolution = 512;
    uint32_t minResolution = 0;
    bool hasCubicResolution = false;
    std::optional<ExplicitGridLayout> gridLayout;
    uint32_t sampleFrequency = 1024;
    uint32_t lodLevels = 0;
    uint32_t clipTileSize = 0;
    SpatialClip::GridBlock gridBlock;
    uint32_t clipTileWorkers = 1;
    std::filesystem::path tileCheckpoints;
    uint32_t maxPolygonsPerNode = SAFE_PER_NODE_POLYGON_LIMIT;
    uint32_t numThreads = 0;           // 0 = auto-detect
    std::string tmpDir = "./tmp";
    bool keepTemp = true;              // default: preserve temp files
    bool useInMemory = false;
    bool useSpecGlossMaterials = false; // default matches Falcor FBX import
    bool visibilityBitmask = true;
    bool projectedAreaVisibility = false;
    bool mirrorNormalSpread = false;
    bool detailedTimings = false;
    bool useSlangProjection = false;
    bool useSlangClip = false;
    bool pbrtInstanced = false;
    bool pbrtDiffuseFallback = false;
    std::filesystem::path pbrtRoot;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-o" && i + 1 < argc) {
            outputPath = argv[++i];
        } else if (arg == "--pbrt-root") {
            if (i + 1 == argc) {
                std::cerr << "--pbrt-root requires a directory.\n";
                return 1;
            }
            pbrtRoot = argv[++i];
        } else if (arg == "--pbrt-instanced") {
            pbrtInstanced = true;
        } else if (arg == "--pbrt-diffuse-fallback") {
            pbrtDiffuseFallback = true;
        } else if (arg == "-r" || arg == "--min-resolution") {
            const std::string_view value = i + 1 < argc ? argv[++i] : "";
            uint32_t n = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
            constexpr uint32_t maxResolution = 1u << PolygonGenerator::NODE_KEY_MAX_DEPTH;
            if (error != std::errc{} || end != value.data() + value.size() || n == 0 || n > maxResolution) {
                std::cerr << arg << " requires an integer in [1, " << maxResolution << "].\n";
                return 1;
            }
            if (arg == "--min-resolution") {
                if ((n & (n - 1)) != 0) {
                    std::cerr << "--min-resolution requires a power of two.\n";
                    return 1;
                }
                minResolution = n;
            } else {
                resolution = n;
                hasCubicResolution = true;
            }
        } else if (arg == "--grid-block" || arg == "--grid-layout") {
            auto read = [&](auto& value) {
                if (i + 1 >= argc) return false;
                const std::string_view word = argv[++i];
                const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
                return error == std::errc{} && end == word.data() + word.size();
            };
            if (arg == "--grid-block") {
                auto& b = gridBlock;
                if (!read(b.divisions) || !read(b.index.x) || !read(b.index.y) || !read(b.index.z) ||
                    !std::has_single_bit(b.divisions) || glm::any(glm::greaterThanEqual(b.index, uint3(b.divisions)))) {
                    std::cerr << "--grid-block requires a power-of-two division count and zero-based X Y Z indices.\n";
                    return 1;
                }
                continue;
            }
            ExplicitGridLayout layout;
            if (!read(layout.origin.x) || !read(layout.origin.y) || !read(layout.origin.z) || !read(layout.pitch) ||
                !read(layout.counts.x) || !read(layout.counts.y) || !read(layout.counts.z)) {
                std::cerr << "--grid-layout requires minX minY minZ pitch countX countY countZ.\n";
                return 1;
            }
            gridLayout = layout;
        } else if (arg == "--projection-backend" || arg == "--clip-backend") {
            const std::string_view backend = i + 1 < argc ? argv[++i] : "";
            if (backend != "cpu" && backend != "slang") {
                std::cerr << arg << " requires cpu or slang.\n";
                return 1;
            }
            if (arg == "--clip-backend") useSlangClip = backend == "slang";
            else useSlangProjection = backend == "slang";
        } else if (arg == "-s" && i + 1 < argc) {
            sampleFrequency = (uint32_t)std::stoul(argv[++i]);
        } else if ((arg == "-l" || arg == "--lod-levels") && i + 1 < argc) {
            lodLevels = (uint32_t)std::stoul(argv[++i]);
        } else if (arg == "--clip-tile-size") {
            const std::string_view value = i + 1 < argc ? argv[++i] : "";
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), clipTileSize);
            if (error != std::errc{} || end != value.data() + value.size() || !std::has_single_bit(clipTileSize)) {
                std::cerr << "--clip-tile-size requires a positive power of two.\n";
                return 1;
            }
        } else if (arg == "--tile-workers") {
            const std::string_view value = i + 1 < argc ? argv[++i] : "";
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), clipTileWorkers);
            if (error != std::errc{} || end != value.data() + value.size() || clipTileWorkers == 0) {
                std::cerr << "--tile-workers requires a positive integer.\n";
                return 1;
            }
        } else if (arg == "--tile-checkpoints") {
            if (++i == argc || !*argv[i]) {
                std::cerr << "--tile-checkpoints requires a directory.\n";
                return 1;
            }
            tileCheckpoints = argv[i];
        } else if (arg == "--lod-mode" || arg == "--lod-method") {
            const std::string_view mode = i + 1 < argc ? argv[++i] : "";
            if (mode != "brute-force" && mode != "bruteforce" && mode != "exact") {
                std::cerr << "Only independently baked LODs are supported. Use --lod-levels N.\n";
                return 1;
            }
        } else if (arg == "--max-polygons-per-node" && i + 1 < argc) {
            maxPolygonsPerNode = (uint32_t)std::stoul(argv[++i]);
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            numThreads = (uint32_t)std::stoul(argv[++i]);
        } else if (arg == "--tmp-dir" && i + 1 < argc) {
            tmpDir = argv[++i];
        } else if (arg == "--keep-temp") {
            keepTemp = true;
        } else if (arg == "--clean") {
            keepTemp = false;
        } else if (arg == "--in-memory") {
            useInMemory = true;
        } else if (arg == "--timings") {
            detailedTimings = true;
        } else if (arg == "--mirror-normal-spread") {
            mirrorNormalSpread = true;
        } else if (arg == "--visible-material") {
            continue; // Compatibility with scripts that explicitly requested visible materials.
        } else if (arg == "--projected-area-visibility") {
            projectedAreaVisibility = true;
        } else if (arg == "--visibility-bitmask") {
            visibilityBitmask = true;
        } else if (arg == "--no-visibility-bitmask") {
            visibilityBitmask = false;
        } else if (arg == "--spec-gloss") {
            useSpecGlossMaterials = true;
        } else if (arg[0] != '-') {
            inputPath = arg;
        }
    }

    if (int(hasCubicResolution) + int(minResolution != 0) + int(gridLayout.has_value()) > 1) {
        std::cerr << "Specify only one of -r, --min-resolution or --grid-layout.\n";
        return 1;
    }
    if (gridBlock.divisions > 1) {
        uint32_t side = hasCubicResolution ? std::bit_ceil(resolution) : 0u;
        if (gridLayout && gridLayout->counts == uint3(gridLayout->counts.x))
            side = gridLayout->counts.x;
        if (!clipTileSize || pbrtInstanced || gridBlock.divisions > (side >> std::min(lodLevels, 31u))) {
            std::cerr << "--grid-block requires -r or a cubic --grid-layout, and --clip-tile-size, with enough cells per block for all LODs.\n";
            return 1;
        }
    }
    if (clipTileSize && (useSlangClip || useInMemory)) {
        std::cerr << "--clip-tile-size uses disk-backed CPU clipping.\n";
        return 1;
    }
    if (clipTileWorkers > 1 && (!clipTileSize || useSlangProjection)) {
        std::cerr << "--tile-workers requires spatial tiles and CPU projection.\n";
        return 1;
    }
    if (!tileCheckpoints.empty() && (!clipTileSize || useSlangProjection)) {
        std::cerr << "--tile-checkpoints requires spatial tiles and CPU projection.\n";
        return 1;
    }

    if (inputPath.empty()) {
        std::cout << "Usage: LargeSceneVoxelization <input model or .pbrt> [options]\n\n"
                  << "Options:\n"
                  << "  --mirror-normal-spread  Fit specular width from visible point normals in zero-roughness lobes\n"
                  << "  -o <path>         Output file (default: <input>_voxelized.bin)\n"
                  << "  --pbrt-root <dir> Resolve PBRT includes and meshes relative to this asset directory\n"
                  << "  --pbrt-instanced  Bake PBRT object prototypes and write a voxel scene .json manifest\n"
                  << "  --pbrt-diffuse-fallback  Use constant diffuse materials for textured or unsupported PBRT materials\n"
                  << "  -r <N>            Cubic grid resolution, rounded up to a power of two (default: 512)\n"
                  << "  --min-resolution <R>  Fit the scene using R or 2R cells per axis (R must be a power of two)\n"
                  << "  --grid-layout <x y z pitch nx ny nz>  Fixed enclosing grid, with a power-of-two count per axis\n"
                  << "  -s <N>            Ray samples per octahedral direction (default: 1024)\n"
                  << "  --clip-backend <cpu|slang>  Clip triangles at the leaf and exact LOD levels (default: cpu)\n"
                  << "  --clip-tile-size <N>  Partition CPU clipping into aligned N-cell cubes (power of two)\n"
                  << "  --grid-block <D X Y Z>  Bake one block from -r or a cubic --grid-layout, D divisions per axis, zero-based\n"
                  << "  --tile-workers <N>  Bake independent CPU tiles concurrently (default: 1)\n"
                  << "  --tile-checkpoints <dir>  Save and reuse completed CPU tiles across attempts\n"
                  << "  --projection-backend <cpu|slang>  Projection maps, visible materials and visibility masks (default: cpu)\n"
                  << "  -l, --lod-levels <N>  Additional coarse LOD levels (0 = leaves only)\n"
                  << "  --max-polygons-per-node <N>  Per-node cap; 0 = unlimited\n"
                  << "  -t, --threads <N> Number of clip/analyze threads (default: auto-detect)\n"
                  << "  --timings         Detailed per-task/per-worker elapsed times (stage times always printed)\n"
                  << "  --tmp-dir <path>  Temp directory for intermediate files (default: ./tmp/)\n"
                  << "  --keep-temp       Keep temp files after completion (default)\n"
                  << "  --clean           Delete temp files after completion\n"
                  << "  --in-memory       Bake leaves in memory; multi-level bakes use disk-backed clipping\n"
                  << "  --spec-gloss      Explicitly use SpecGloss input conversion (default: MetalRough)\n";
        std::cout << "  --projected-area-visibility  Also bake total projected areas for ratio visibility (.vpa)\n";
        std::cout << "  --visibility-bitmask     Bake per-voxel ray visibility into paired .vbm masks (default)\n";
        std::cout << "  --no-visibility-bitmask  Write geometry and 8-lobe visible material without the default .vbm masks\n";
        return 0;
    }

    if (outputPath.empty()) {
        auto dot = inputPath.find_last_of('.');
        outputPath = (dot != std::string::npos ? inputPath.substr(0, dot) : inputPath) +
                     (pbrtInstanced ? "_voxelized.json" : "_voxelized.bin");
    }
    if (pbrtInstanced && (std::filesystem::path(inputPath).extension() != ".pbrt" ||
                         std::filesystem::path(outputPath).extension() != ".json" || useInMemory)) {
        std::cerr << "--pbrt-instanced requires a .pbrt input, a .json output and disk-backed baking.\n";
        return 1;
    }

    if (numThreads == 0)
        numThreads = std::max(1u, std::thread::hardware_concurrency());

    VoxelizationConfig config;
    config.baseResolution = resolution;
    config.minResolution = minResolution;
    config.gridLayout = gridLayout;
    config.visibilityBitmask = visibilityBitmask;
    config.projectedAreaVisibility = projectedAreaVisibility;
    config.mirrorNormalSpread = mirrorNormalSpread;
    config.sampleFrequency = sampleFrequency;
    config.useSpecGlossMaterials = useSpecGlossMaterials;
    config.pbrtAssetRoot = pbrtRoot;
    config.pbrtDiffuseFallback = pbrtDiffuseFallback;
    config.lodLevels = lodLevels;
    config.clipTileSize = clipTileSize;
    config.gridBlock = gridBlock;
    config.clipTileWorkers = clipTileWorkers;
    config.tileCheckpoints = tileCheckpoints;
    config.maxPolygonsPerNode = maxPolygonsPerNode;
    config.detailedTimings = detailedTimings;

    std::cout << "=== LargeSceneVoxelization ===" << std::endl;
    std::cout << "  Input:       " << inputPath << std::endl;
    std::cout << "  Output:      " << outputPath << std::endl;
    if (gridLayout)
        std::cout << "  Grid layout: " << gridLayout->counts.x << " x " << gridLayout->counts.y << " x "
                  << gridLayout->counts.z << ", pitch " << gridLayout->pitch << ", min (" << gridLayout->origin.x
                  << ", " << gridLayout->origin.y << ", " << gridLayout->origin.z << ")\n";
    else if (minResolution)
        std::cout << "  Min resolution: " << minResolution << " (scene-fitted grid)" << std::endl;
    else
        std::cout << "  Resolution:  " << resolution << std::endl;
    std::cout << "  Samples:     " << sampleFrequency << std::endl;
    std::cout << "  Clip:        " << (useSlangClip ? "slang" : "cpu") << std::endl;
    std::cout << "  Projection:  " << (useSlangProjection ? "slang" : "cpu") << std::endl;
#if !defined(LSV_MASK_BVH)
    if (visibilityBitmask)
        std::cout << "  Bitmask:     voxel-local ray tracing, " << VisibilityMask::SampleCount
                  << " sample slots x " << VisibilityMask::DirectionCount << " directions\n";
#endif
    std::cout << "  Octa SPP:    " << OCTA_SAMPLES_PER_TEXEL << std::endl;
    std::cout << "  LOD levels:  " << lodLevels << std::endl;
    if (clipTileSize) std::cout << "  Clip tiles:  " << clipTileSize << " leaf cells per side\n";
    if (useInMemory && lodLevels > 0) {
        std::cout << "  Requested coarse LODs use disk-backed clipping.\n";
        useInMemory = false;
    }
    std::cout << "  Poly cap:    " << maxPolygonsPerNode
              << (maxPolygonsPerNode == 0 ? " (unlimited)" : "") << std::endl;
    std::cout << "  Threads:     " << numThreads << std::endl;
    std::cout << "  Mode:        " << (useInMemory ? "in-memory" : "disk-backed") << std::endl;
    std::cout << "  Materials:   " << (useSpecGlossMaterials ? "SpecGloss" : "MetalRough") << std::endl;
    std::cout << "  Timings:     " << (detailedTimings ? "detailed (adds measurement overhead)" : "stages only") << std::endl;
    if (!useInMemory) {
        std::cout << "  Temp dir:    " << tmpDir << std::endl;
        std::cout << "  Keep temp:   " << (keepTemp ? "yes" : "no") << std::endl;
    }

    auto start = std::chrono::steady_clock::now();

    bool ok = false;
    try {
        BakeProjectionFactory projector;
        ClipPhase::ClipBackend clipper;
        if (useSlangProjection || useSlangClip) {
#if LSV_HAS_SLANG
            auto device = std::make_shared<SlangProjection>(std::max(1u, sampleFrequency));
            if (useSlangProjection) projector = SlangBakeProjection::makeFactory(device, visibilityBitmask);
            if (useSlangClip) clipper = SlangBakeClip::makeBackend(device);
#else
            if (useSlangClip)
                throw std::runtime_error("Slang clipping is unavailable in this build. Rebuild with LSV_ENABLE_SLANG=ON and the Slang SDK.");
            throw std::runtime_error("Slang projection is unavailable in this build. Rebuild with LSV_ENABLE_SLANG=ON and the Slang SDK.");
#endif
        }
        SceneVoxelization voxelizer(config, std::move(projector), std::move(clipper));
        voxelizer.setTmpDir(tmpDir);
        voxelizer.setNumThreads(numThreads);
        voxelizer.setKeepTemp(keepTemp);
        if (pbrtInstanced) {
            BakeTiming::Stage load("Load PBRT scene");
            auto scene = readPbrtScene(inputPath, pbrtRoot, pbrtDiffuseFallback);
            load.stop();
            ok = bakePbrtObjects(voxelizer, std::move(scene), outputPath, tmpDir);
        } else {
            ok = useInMemory ? voxelizer.process(inputPath, outputPath) : voxelizer.processDisk(inputPath, outputPath);
        }
    } catch (const std::exception& error) {
        std::cerr << "Voxelization failed: " << error.what() << std::endl;
        return 1;
    }

    auto end = std::chrono::steady_clock::now();

    if (ok) {
        auto seconds = std::chrono::duration<double>(end - start).count();
        std::cout << "\nVoxelization completed in " << seconds << "s." << std::endl;
    }

    return ok ? 0 : 1;
}
