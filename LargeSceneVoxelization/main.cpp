#include "SceneVoxelization.h"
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

int main(int argc, char* argv[]) {
    std::string inputPath;
    std::string outputPath;
    uint32_t resolution = 512;
    uint32_t minResolution = 0;
    bool hasCubicResolution = false;
    std::optional<ExplicitGridLayout> gridLayout;
    uint32_t sampleFrequency = 1024;
    uint32_t lodLevels = 0;
    uint32_t maxPolygonsPerNode = SAFE_PER_NODE_POLYGON_LIMIT;
    uint32_t numThreads = 0;           // 0 = auto-detect
    std::string tmpDir = "./tmp";
    bool keepTemp = true;              // default: preserve temp files
    bool useInMemory = false;
    bool useSpecGlossMaterials = false; // default matches Falcor FBX import
    bool visibilityBitmask = true;
    bool mirrorNormalSpread = false;
    bool detailedTimings = false;
    bool useSlangProjection = false;
    bool useSlangClip = false;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-o" && i + 1 < argc) {
            outputPath = argv[++i];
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
        } else if (arg == "--grid-layout") {
            auto read = [&](auto& value) {
                if (i + 1 >= argc) return false;
                const std::string_view word = argv[++i];
                const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
                return error == std::errc{} && end == word.data() + word.size();
            };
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

    if (inputPath.empty()) {
        std::cout << "Usage: LargeSceneVoxelization <input.fbx> [options]\n\n"
                  << "Options:\n"
                  << "  --mirror-normal-spread  Fit specular width from visible point normals in zero-roughness lobes\n"
                  << "  -o <path>         Output file (default: <input>_voxelized.bin)\n"
                  << "  -r <N>            Cubic grid resolution, rounded up to a power of two (default: 512)\n"
                  << "  --min-resolution <R>  Fit the scene using R or 2R cells per axis (R must be a power of two)\n"
                  << "  --grid-layout <x y z pitch nx ny nz>  Fixed enclosing grid, with a power-of-two count per axis\n"
                  << "  -s <N>            Ray samples per octahedral direction (default: 1024)\n"
                  << "  --clip-backend <cpu|slang>  Clip triangles at the leaf and exact LOD levels (default: cpu)\n"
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
        std::cout << "  --no-visibility-bitmask  Write geometry and 8-lobe visible material without the default .vbm masks\n";
        return 0;
    }

    if (outputPath.empty()) {
        auto dot = inputPath.find_last_of('.');
        outputPath = (dot != std::string::npos ? inputPath.substr(0, dot) : inputPath) + "_voxelized.bin";
    }

    if (numThreads == 0)
        numThreads = std::max(1u, std::thread::hardware_concurrency());

    VoxelizationConfig config;
    config.baseResolution = resolution;
    config.minResolution = minResolution;
    config.gridLayout = gridLayout;
    config.visibilityBitmask = visibilityBitmask;
    config.mirrorNormalSpread = mirrorNormalSpread;
    config.sampleFrequency = sampleFrequency;
    config.useSpecGlossMaterials = useSpecGlossMaterials;
    config.lodLevels = lodLevels;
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
    std::cout << "  Octa SPP:    " << OCTA_SAMPLES_PER_TEXEL << std::endl;
    std::cout << "  LOD levels:  " << lodLevels << std::endl;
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
        ok = useInMemory ? voxelizer.process(inputPath, outputPath) : voxelizer.processDisk(inputPath, outputPath);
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
