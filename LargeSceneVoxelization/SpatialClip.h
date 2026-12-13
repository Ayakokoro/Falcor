#pragma once

#include "ClipPhase.h"
#include <bit>
#include <unordered_map>
#include <unordered_set>

namespace SpatialClip {

constexpr uint32_t WholeInstance = UINT32_MAX;

struct WorkItem {
    uint32_t instance;
    uint32_t triangle = WholeInstance;
};

struct TileWork {
    ClipPhase::ClipTile tile;
    std::vector<std::vector<WorkItem>> workers;
};

// A cubic subtree of the scene-fitted grid, in units of whole blocks.
// The default (one division) covers the complete scene.
struct GridBlock {
    uint32_t divisions = 1;
    uint3 index{0};
};

class Job {
public:
    Job(const InstancedScene& scene, const GridData& grid, uint32_t maxDepth,
        uint32_t tileEdge, uint32_t threads, GridBlock block = {})
        : mScene(scene), mGrid(grid), mDepth(maxDepth),
          mTileLevel(maxDepth - (std::bit_width(tileEdge) - 1)),
          mTileEdge(tileEdge), mWorkers(ClipPhase::workerCount(scene, threads)),
          mClipMax(ClipPhase::lastCellInterior(grid)), mInvVoxelSize(1.f / grid.voxelSize)
    {
        if (scene.instances.size() > UINT32_MAX)
            throw std::overflow_error("Too many instances for the clipping reference format.");
        const int tiles = int((1u << mTileLevel) / block.divisions);
        mFirstTile = int3(block.index) * tiles;
        mLastTile = mFirstTile + int3(tiles - 1);
    }

    std::vector<TileWork> bin() const {
        std::unordered_map<uint64_t, TileWork> bins;
        const auto append = [&](const AABBInt& bounds, WorkItem item) {
            const int3 lo = glm::max(mFirstTile, int3(bounds.xMin, bounds.yMin, bounds.zMin) / int(mTileEdge));
            const int3 hi = glm::min(mLastTile, int3(bounds.xMax, bounds.yMax, bounds.zMax) / int(mTileEdge));
            if (glm::any(glm::greaterThan(lo, hi))) return;
            for (int z = lo.z; z <= hi.z; ++z)
                for (int y = lo.y; y <= hi.y; ++y)
                    for (int x = lo.x; x <= hi.x; ++x) {
                        const int3 cell(x, y, z);
                        const auto key = PolygonGenerator::makeNodeKey(mTileLevel, cell);
                        auto [bin, inserted] = bins.try_emplace(key);
                        if (inserted) {
                            bin->second.tile = {cell, mTileLevel};
                            bin->second.workers.resize(mWorkers);
                        }
                        bin->second.workers[item.instance % mWorkers].push_back(item);
                    }
        };

        for (size_t i = 0; i < mScene.instances.size(); ++i) {
            const auto& instance = mScene.instances[i];
            const auto& mesh = mScene.meshes[instance.meshID];
            if (mesh.triangles.empty()) continue;
            const uint32_t instanceID = static_cast<uint32_t>(i);
            const AABBInt bounds = instanceBounds(instance, mesh);
            // Cull by the transformed bounding box before expanding instanced meshes.
            // Keep original vertices in the global frame for triangles crossing a face.
            if (glm::any(glm::lessThan(int3(bounds.xMax, bounds.yMax, bounds.zMax) / int(mTileEdge), mFirstTile)) ||
                glm::any(glm::greaterThan(int3(bounds.xMin, bounds.yMin, bounds.zMin) / int(mTileEdge), mLastTile)))
                continue;
            const uint64_t tileCount =
                uint64_t(bounds.xMax / mTileEdge - bounds.xMin / mTileEdge + 1) *
                (bounds.yMax / mTileEdge - bounds.yMin / mTileEdge + 1) *
                (bounds.zMax / mTileEdge - bounds.zMin / mTileEdge + 1);
            // Only index individual triangles for large meshes spanning several
            // tiles. Small instanced meshes share a compact reference per tile.
            if (tileCount <= 4 || mesh.triangles.size() < 1024) {
                append(bounds, {instanceID});
                continue;
            }
            for (uint32_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
                AABBInt triangleBounds;
                triangleBounds.init();
                const auto& indices = mesh.triangles[triangle];
                for (uint32_t v = 0; v < 3; ++v)
                    triangleBounds.accumulate(gridCell(mesh.positions[indices[v]], instance.transform));
                append(triangleBounds, {instanceID, triangle});
            }
        }

        std::vector<TileWork> tiles;
        tiles.reserve(bins.size());
        for (auto& [key, tile] : bins) tiles.push_back(std::move(tile));
        std::sort(tiles.begin(), tiles.end(), [](const TileWork& a, const TileWork& b) {
            return PolygonGenerator::makeNodeKey(a.tile.level, a.tile.cell) <
                   PolygonGenerator::makeNodeKey(b.tile.level, b.tile.cell);
        });
        return tiles;
    }

    bool collectLeaves(const TileWork& work, std::unordered_set<uint64_t>& leaves) const {
        std::vector<std::unordered_set<uint64_t>> perWorker(mWorkers);
        runWorkers(work, [&](uint32_t worker, const std::vector<WorkItem>& items) {
            visit(work.tile, items, mDepth,
                [&](uint32_t level, const int3& cell, uint32_t, const TriangleRef&, const Triangle&, Polygon&) {
                    if (level == mDepth)
                        perWorker[worker].insert(PolygonGenerator::makeNodeKey(level, cell));
                });
        });
        const size_t previous = leaves.size();
        for (auto& keys : perWorker) leaves.merge(keys);
        return leaves.size() != previous;
    }

    ClipPhase::ClipResult writeTile(const TileWork& work, uint32_t target,
                                   const std::filesystem::path& directory) const
    {
        ClipPhase::ClipResult result{{}, directory, 0, target};
        if (!std::filesystem::create_directory(directory))
            throw std::runtime_error("Cannot create clip tile directory " + directory.string());
        std::vector<std::filesystem::path> shards(mWorkers);
        std::vector<uint64_t> entries(mWorkers, 0);
        try {
            runWorkers(work, [&](uint32_t worker, const std::vector<WorkItem>& items) {
                shards[worker] = directory / ("thread_" + PolygonSerializer::pad4(worker) + ".bin");
                PolygonSerializer::BufferedShardWriter writer(shards[worker], worker);
                visit(work.tile, items, target,
                    [&](uint32_t level, const int3& cell, uint32_t scale,
                        const TriangleRef& ref, const Triangle& triangle, Polygon& polygon) {
                        if (level == target)
                            ClipPhase::writeClippedPolygon(writer, level, cell, scale, ref, triangle, polygon);
                    });
                entries[worker] = writer.finish();
            });
        } catch (...) {
            std::error_code ignored;
            for (const auto& shard : shards)
                if (!shard.empty()) std::filesystem::remove(shard, ignored);
            std::filesystem::remove(directory, ignored);
            throw;
        }
        for (uint32_t worker = 0; worker < mWorkers; ++worker) {
            if (!shards[worker].empty()) result.shardFiles.push_back(std::move(shards[worker]));
            result.totalPolygonsClipped += entries[worker];
        }
        return result;
    }

private:
    int3 gridCell(const float3& position, const glm::mat4& transform) const {
        return int3(glm::clamp(ClipPhase::localToVoxel(position, transform, mGrid.gridMin, mInvVoxelSize),
                               float3(0), mClipMax));
    }

    AABBInt instanceBounds(const MeshInstance& instance, const MeshGeometry& mesh) const {
        AABBInt bounds;
        bounds.init();
        for (uint32_t corner = 0; corner < 8; ++corner) {
            const float3 point(corner & 1 ? mesh.localMax.x : mesh.localMin.x,
                               corner & 2 ? mesh.localMax.y : mesh.localMin.y,
                               corner & 4 ? mesh.localMax.z : mesh.localMin.z);
            bounds.accumulate(gridCell(point, instance.transform));
        }
        return bounds;
    }

    template<typename Worker>
    void runWorkers(const TileWork& work, const Worker& worker) const {
        std::vector<std::future<void>> tasks;
        for (uint32_t index = 0; index < mWorkers; ++index) {
            if (work.workers[index].empty()) continue;
            tasks.push_back(std::async(std::launch::async, [&, index] {
                worker(index, work.workers[index]);
            }));
        }
        for (auto& task : tasks) task.get();
    }

    template<typename Sink>
    void visit(const ClipPhase::ClipTile& tile, const std::vector<WorkItem>& items,
               uint32_t target, const Sink& sink) const
    {
        const int scale = 1 << (mDepth - target);
        for (const auto& item : items) {
            const auto& instance = mScene.instances[item.instance];
            const auto& mesh = mScene.meshes[instance.meshID];
            const uint32_t first = item.triangle == WholeInstance ? 0 : item.triangle;
            const size_t end = item.triangle == WholeInstance ? mesh.triangles.size() : size_t(first) + 1;
            for (uint32_t index = first; index < end; ++index) {
                Triangle triangle = ClipPhase::makeTriangle(mesh, instance.transform, index,
                                                           mGrid.gridMin, mInvVoxelSize, mClipMax);
                const TriangleRef ref{instance.meshID, index, mesh.materialID, item.instance};
                const auto bounds = triangle.calcAABBInt();
                if (bounds.xMin != bounds.xMax || bounds.yMin != bounds.yMax || bounds.zMin != bounds.zMax) {
                    ClipPhase::clipHierarchy(ref, triangle, bounds, int3(0), 0, mDepth, target, sink, &tile);
                    continue;
                }
                const int3 leaf(bounds.xMin, bounds.yMin, bounds.zMin);
                if (leaf / int(mTileEdge) != tile.cell) continue;
                // This triangle fits unchanged in the leaf and every parent, so
                // it has the same winding and area throughout the clip walk.
                Polygon polygon{};
                polygon.count = 3;
                std::copy_n(triangle.vertices, 3, polygon.vertices);
                if (polygon.calcArea() > ClipPhase::MinPolygonArea)
                    sink(target, leaf / scale, scale, ref, triangle, polygon);
            }
        }
    }

    const InstancedScene& mScene;
    const GridData& mGrid;
    uint32_t mDepth;
    uint32_t mTileLevel;
    uint32_t mTileEdge;
    uint32_t mWorkers;
    float3 mClipMax;
    float3 mInvVoxelSize;
    int3 mFirstTile, mLastTile;
};

} // namespace SpatialClip
