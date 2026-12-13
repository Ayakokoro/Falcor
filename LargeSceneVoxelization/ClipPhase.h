#pragma once
#include "BakeTiming.h"
#include "Types.h"
#include "Triangle.h"
#include "AABB.h"
#include "GridData.h"
#include "SceneLoader.h"
#include "VoxelizationUtility.h"
#include "PolygonSerializer.h"
#include "PolygonGenerator.h"
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>
#include <atomic>
#include <iostream>
#include <algorithm>
#include <string>

namespace ClipPhase {

using PolygonSink = std::function<void(const int3&, const Polygon&)>;
using ClipBackend = std::function<void(const InstancedScene&, const GridData&, uint32_t maxDepth,
                                       uint32_t targetLevel, uint32_t partitions, const PolygonSink&)>;

constexpr float MinPolygonArea = 1e-8f;

struct ClipResult {
    std::vector<std::filesystem::path> shardFiles;
    std::filesystem::path shardDir;
    uint64_t totalPolygonsClipped = 0;
    uint32_t targetLevel = 0;
};

// ---- Transform helpers (mirror SceneVoxelization private statics) ----

static inline float3 localToVoxel(const float3& localPos, const glm::mat4& worldM,
                                   const float3& gridMin, const float3& invVoxelSize) {
    glm::vec4 wp = worldM * glm::vec4(localPos, 1.0f);
    return float3(
        (wp.x - gridMin.x) * invVoxelSize.x,
        (wp.y - gridMin.y) * invVoxelSize.y,
        (wp.z - gridMin.z) * invVoxelSize.z
    );
}

// TODO:Correct transformed normal
static inline float3 transformNormal(const float3& localNormal, const glm::mat4& worldM) {
    glm::mat3 rot(worldM);
    glm::vec3 wn = rot * glm::vec3(localNormal.x, localNormal.y, localNormal.z);
    return safeNormalize(float3(wn.x, wn.y, wn.z));
}

// A triangle on an outer grid face belongs to the last cell, including on
// short axes of the virtual cubic tree. Keep floor(position) in that cell.
inline float3 lastCellInterior(const GridData& grid) {
    return {std::nextafter(float(grid.voxelCount.x), 0.f), std::nextafter(float(grid.voxelCount.y), 0.f),
            std::nextafter(float(grid.voxelCount.z), 0.f)};
}

inline Triangle makeTriangle(const MeshGeometry& mesh, const glm::mat4& worldM, uint32_t localTid,
                             const float3& gridMin, const float3& invVoxelSize, const float3& clipMax) {
    Triangle tri;
    const uint3 indices = mesh.triangles[localTid];
    for (unsigned i = 0; i < 3; ++i) {
        const auto idx = indices[i];
        tri.vertices[i] = glm::clamp(localToVoxel(mesh.positions[idx], worldM, gridMin, invVoxelSize), float3(0), clipMax);
        tri.uvs[i] = mesh.texCoords[idx];
        tri.normals[i] = transformNormal(mesh.normals[idx], worldM);
    }
    tri.buildTBN();
    return tri;
}

struct LevelTarget {
    uint32_t level;
    std::string phaseName;
};

struct ClipTile {
    int3 cell;
    uint32_t level;
};

inline void removeShards(const ClipResult& result) noexcept {
    std::error_code ignored;
    for (const auto& path : result.shardFiles) {
        if (std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ignored)))
            std::filesystem::remove(path, ignored);
    }
    if (std::filesystem::is_directory(std::filesystem::symlink_status(result.shardDir, ignored)))
        std::filesystem::remove(result.shardDir, ignored); // Only removes an empty directory.
}

// Evaluate each box against the original triangle. A rejected ancestor prunes
// its subtree, irrespective of whether that ancestor is an output level.
template<typename Sink>
static void clipHierarchy(
    const TriangleRef& ref, Triangle& tri, const AABBInt& triAABB,
    const int3& nodeCell, uint32_t level, uint32_t maxDepth, uint32_t targetLevel,
    const Sink& sink, const ClipTile* tile = nullptr)
{
    uint32_t scale = 1u << (maxDepth - level);
    float3 minPoint = float3(nodeCell) * (float)scale;
    float3 maxPoint = minPoint + float3((float)scale);

    Polygon polygon = VoxelizationUtility::BoxClipTriangle(minPoint, maxPoint, tri);
    if (polygon.count < 3 || polygon.calcArea() <= MinPolygonArea)
        return;

    sink(level, nodeCell, scale, ref, tri, polygon);
    if (level == targetLevel) return;

    int childScale = (int)(scale >> 1);
    // Keep the same ancestor clipping as a full-scene scan. Before reaching
    // the tile, only the child on its path can contribute to this partition.
    if (tile && level < tile->level) {
        const int divisor = 1 << (tile->level - level - 1);
        const int3 childCell = tile->cell / divisor;
        const int3 childMin = childCell * childScale;
        const int3 childMax = childMin + childScale - 1;
        if (triAABB.xMax >= childMin.x && triAABB.xMin <= childMax.x &&
            triAABB.yMax >= childMin.y && triAABB.yMin <= childMax.y &&
            triAABB.zMax >= childMin.z && triAABB.zMin <= childMax.z)
            clipHierarchy(ref, tri, triAABB, childCell, level + 1, maxDepth, targetLevel, sink, tile);
        return;
    }
    for (uint32_t ci = 0; ci < 8; ci++) {
        int3 childCell = nodeCell * 2 + int3(
            (int)(ci & 1), (int)((ci >> 1) & 1), (int)((ci >> 2) & 1));
        int3 childMin = childCell * childScale;
        int3 childMax = childMin + childScale - 1;

        if (triAABB.xMax < childMin.x || triAABB.xMin > childMax.x ||
            triAABB.yMax < childMin.y || triAABB.yMin > childMax.y ||
            triAABB.zMax < childMin.z || triAABB.zMin > childMax.z)
            continue;
        clipHierarchy(ref, tri, triAABB, childCell, level + 1, maxDepth, targetLevel, sink, tile);
    }
}

inline void writeClippedPolygon(
    PolygonSerializer::BufferedShardWriter& writer, uint32_t level, const int3& cell,
    uint32_t scale, const TriangleRef& ref, const Triangle& triangle, Polygon& polygon)
{
    const float invScale = 1.0f / float(scale);
    for (uint32_t v = 0; v < polygon.count; ++v)
        polygon.vertices[v] *= invScale;
    polygon.normal = {triangle.TBN[0].z, triangle.TBN[1].z, triangle.TBN[2].z};
    polygon.triRef = ref;
    writer.append(PolygonGenerator::makeNodeKey(level, cell), polygon);
}

inline uint32_t workerCount(const InstancedScene& scene, uint32_t requested) {
    if (requested == 0) requested = std::thread::hardware_concurrency();
    return std::max(1u, std::min(requested, static_cast<uint32_t>(scene.instances.size())));
}

struct ThreadStats {
    std::vector<uint64_t> entriesByTarget;
    size_t openedShards = 0;
    uint64_t trianglesProcessed = 0;
    uint32_t instances = 0;
    double wall = 0;
};

static void clipWorker(
    uint32_t threadId, uint32_t numThreads, const InstancedScene& scene, const GridData& grid,
    uint32_t maxDepth, uint32_t deepest, const std::vector<ClipResult>& results,
    std::atomic<uint64_t>& progress, const std::atomic<bool>& cancelled, ThreadStats& stats)
{
    BakeTiming::Scope workerTimer(&stats.wall);
    std::vector<PolygonSerializer::BufferedShardWriter> writers;
    writers.reserve(results.size());
    std::vector<PolygonSerializer::BufferedShardWriter*> writersByLevel(deepest + 1, nullptr);
    // Keep a bounded number of persistent streams, including when baking every
    // level on a many-core machine. The shard order and worker count stay fixed.
    const bool reopenBetweenFlushes = results.size() * numThreads > 256;
    for (const auto& result : results) {
        writers.emplace_back(result.shardFiles[threadId], threadId, reopenBetweenFlushes);
        ++stats.openedShards;
        writersByLevel[result.targetLevel] = &writers.back();
    }
    const float3 clipMax = lastCellInterior(grid);
    const float3 invVoxelSize(1.0f / grid.voxelSize.x,
                              1.0f / grid.voxelSize.y,
                              1.0f / grid.voxelSize.z);
    const auto writeNode = [&](uint32_t level, const int3& cell, uint32_t scale,
                               const TriangleRef& ref, const Triangle& triangle, Polygon& polygon) {
        if (auto* writer = writersByLevel[level])
            writeClippedPolygon(*writer, level, cell, scale, ref, triangle, polygon);
    };

    // Round-robin order matches the original single-level CPU shards.
    for (size_t i = threadId; i < scene.instances.size(); i += numThreads) {
        const auto instIdx = static_cast<uint32_t>(i);
        const auto& instance = scene.instances[i];
        const auto& mesh = scene.meshes[instance.meshID];
        ++stats.instances;
        for (size_t start = 0; start < mesh.triangles.size(); start += 1024) {
            if (cancelled.load(std::memory_order_relaxed)) return;
            const size_t end = std::min(start + 1024, mesh.triangles.size());
            for (size_t t = start; t < end; ++t) {
                const auto triangleID = static_cast<uint32_t>(t);
                Triangle tri = makeTriangle(mesh, instance.transform, triangleID, grid.gridMin, invVoxelSize, clipMax);
                const TriangleRef ref{instance.meshID, triangleID, mesh.materialID, instIdx};
                clipHierarchy(ref, tri, tri.calcAABBInt(), int3(0), 0, maxDepth, deepest, writeNode);
            }
            stats.trianglesProcessed += end - start;
            progress.fetch_add(end - start, std::memory_order_relaxed);
        }
    }
    for (auto& writer : writers)
        stats.entriesByTarget.push_back(writer.finish());
}

// Results and their shard files retain target order and worker order respectively.
inline std::vector<ClipResult> executeLevels(
    const InstancedScene& scene, const GridData& grid, uint32_t maxDepth,
    const std::vector<LevelTarget>& targets, const std::filesystem::path& tmpDir,
    uint32_t numThreads, bool detailedTimings = false)
{
    if (targets.empty() || maxDepth > PolygonGenerator::NODE_KEY_MAX_DEPTH)
        throw std::invalid_argument("Invalid CPU clip targets or tree depth.");
    numThreads = workerCount(scene, numThreads);
    std::vector<ClipResult> results;
    uint32_t deepest = 0;
    for (const auto& target : targets) {
        const auto dir = (tmpDir / target.phaseName).lexically_normal();
        if (target.level > maxDepth || std::any_of(results.begin(), results.end(), [&](const ClipResult& r) {
                return r.targetLevel == target.level || r.shardDir == dir;
            }))
            throw std::invalid_argument("CPU clip targets need distinct levels and shard directories within the tree depth.");
        ClipResult result;
        result.shardDir = dir;
        result.targetLevel = target.level;
        for (uint32_t t = 0; t < numThreads; ++t)
            result.shardFiles.push_back(dir / ("thread_" + PolygonSerializer::pad4(t) + ".bin"));
        results.push_back(std::move(result));
        deepest = std::max(deepest, target.level);
    }

    uint64_t totalTriangles = 0;
    for (const auto& instance : scene.instances)
        totalTriangles += scene.meshes[instance.meshID].triangles.size();
    std::cout << "  [Clip] Spawning " << numThreads << " threads for " << scene.instances.size()
              << " instances, " << totalTriangles << " total triangles" << std::endl;

    std::atomic<uint64_t> progress{0};
    std::atomic<bool> cancelled{false};
    std::vector<ThreadStats> stats(numThreads);
    std::vector<std::future<void>> workers;
    workers.reserve(numThreads);
    std::vector<bool> createdDirs(results.size());
    try {
        for (size_t i = 0; i < results.size(); ++i)
            createdDirs[i] = std::filesystem::create_directories(results[i].shardDir);
        for (uint32_t t = 0; t < numThreads; ++t) {
            workers.push_back(std::async(std::launch::async, [&, t] {
                try {
                    clipWorker(t, numThreads, scene, grid, maxDepth, deepest, results, progress, cancelled, stats[t]);
                } catch (...) {
                    cancelled.store(true, std::memory_order_relaxed);
                    throw;
                }
            }));
        }
        for (auto& worker : workers) {
            while (worker.wait_for(std::chrono::milliseconds(500)) == std::future_status::timeout) {
                const auto done = progress.load(std::memory_order_relaxed);
                if (totalTriangles)
                    std::cout << "\r  [Clip] " << done << "/" << totalTriangles
                              << " triangles (" << (done * 100 / totalTriangles) << "%)" << std::flush;
            }
            worker.get();
        }
    } catch (...) {
        cancelled.store(true, std::memory_order_relaxed);
        for (auto& worker : workers)
            if (worker.valid()) worker.wait();
        // An open failure can occur at different levels in different workers.
        // Leave pre-existing paths alone if this invocation never opened them.
        std::error_code ignored;
        for (size_t l = 0; l < results.size(); ++l) {
            for (uint32_t t = 0; t < numThreads; ++t)
                if (l < stats[t].openedShards)
                    std::filesystem::remove(results[l].shardFiles[t], ignored);
            if (createdDirs[l]) std::filesystem::remove(results[l].shardDir, ignored);
        }
        throw;
    }

    uint64_t processed = 0;
    for (const auto& worker : stats) {
        processed += worker.trianglesProcessed;
        for (size_t i = 0; i < results.size(); ++i)
            results[i].totalPolygonsClipped += worker.entriesByTarget[i];
    }
    std::cout << "\n  [Clip] CPU scene scans: 1, levels: " << results.size()
              << ", triangles processed: " << processed << std::endl;
    if (detailedTimings) {
        double sum = 0, longest = 0;
        std::ostringstream out;
        out << std::fixed << std::setprecision(6);
        out << "  [Timing] Clip " << (targets.size() == 1 ? targets.front().phaseName : "exact LODs")
            << " workers (elapsed, including shard I/O):\n";
        for (uint32_t t = 0; t < numThreads; ++t) {
            const auto& s = stats[t];
            sum += s.wall;
            longest = std::max(longest, s.wall);
            out << "    worker " << t << ": wall=" << s.wall << " s, instances=" << s.instances
                << ", triangles=" << s.trianglesProcessed << ", polygons="
                << std::accumulate(s.entriesByTarget.begin(), s.entriesByTarget.end(), uint64_t(0)) << '\n';
        }
        out << "    summed worker elapsed=" << sum << " s, max/mean="
            << (sum > 0 ? longest * numThreads / sum : 0) << '\n';
        std::cout << out.str() << std::flush;
    }
    for (const auto& result : results) {
        std::cout << "  [Clip] Level " << result.targetLevel << " phase complete: "
                  << result.totalPolygonsClipped << " total polygon entries across "
                  << result.shardFiles.size() << " shard files" << std::endl;
    }
    return results;
}

inline ClipResult executeLevel(
    const InstancedScene& scene, const GridData& grid, uint32_t maxDepth, uint32_t targetLevel,
    const std::filesystem::path& tmpDir, uint32_t numThreads, const std::string& phaseName,
    bool detailedTimings = false, const ClipBackend& clipper = {})
{
    if (targetLevel > maxDepth) {
        std::cerr << "  [Clip] ERROR: target level " << targetLevel
                  << " exceeds maxDepth " << maxDepth << std::endl;
        return {};
    }
    if (!clipper) {
        auto results = executeLevels(scene, grid, maxDepth, {{targetLevel, phaseName}}, tmpDir, numThreads, detailedTimings);
        return std::move(results.front());
    }

    const auto clipDir = tmpDir / phaseName;
    std::filesystem::create_directories(clipDir);
    const auto path = clipDir / "thread_0000.bin";
    ClipResult result{{}, clipDir, 0, targetLevel};
    try {
        PolygonSerializer::BufferedShardWriter writer(path, 0);
        result.shardFiles.push_back(path);
        clipper(scene, grid, maxDepth, targetLevel, workerCount(scene, numThreads), [&](const int3& cell, const Polygon& polygon) {
            writer.append(PolygonGenerator::makeNodeKey(targetLevel, cell), polygon);
        });
        result.totalPolygonsClipped = writer.finish();
    } catch (...) {
        removeShards(result);
        throw;
    }
    return result;
}

// Backward-compatible leaf-only entry point used by existing callers.
inline ClipResult execute(
    const InstancedScene& scene,
    const GridData& grid,
    uint32_t maxDepth,
    const std::filesystem::path& tmpDir,
    uint32_t numThreads)
{
    return executeLevel(scene, grid, maxDepth, maxDepth, tmpDir,
                        numThreads, "clip");
}

} // namespace ClipPhase
