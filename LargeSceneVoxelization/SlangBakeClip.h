#pragma once

#include "ClipPhase.h"
#include "SlangProjection.h"

// One ordered stream per level. A triangle may span any number of batches.
class SlangBakeClip {
public:
    static ClipPhase::ClipBackend makeBackend(std::shared_ptr<SlangProjection> device) {
        return [device](const InstancedScene& scene, const GridData& grid, uint32_t maxDepth,
                        uint32_t targetLevel, uint32_t partitions, const ClipPhase::PolygonSink& sink) {
            SlangBakeClip batch(*device, maxDepth, targetLevel, sink);
            const float3 invVoxelSize = float3(1) / grid.voxelSize;
            const float3 clipMax = ClipPhase::lastCellInterior(grid);
            // Match the order in which MergePhase scans the CPU workers' shards.
            // A per-node cap must retain the same source polygons on both backends.
            for (uint32_t worker = 0; worker < partitions; ++worker) {
                for (size_t i = worker; i < scene.instances.size(); i += partitions) {
                    const auto& instance = scene.instances[i];
                    const auto& mesh = scene.meshes[instance.meshID];
                    for (uint32_t t = 0; t < mesh.triangles.size(); ++t) {
                        Triangle tri = ClipPhase::makeTriangle(mesh, instance.transform, t, grid.gridMin, invVoxelSize, clipMax);
                        batch.add(tri, {instance.meshID, t, mesh.materialID, static_cast<uint32_t>(i)});
                    }
                }
            }
            batch.flush();
            std::cout << "  [Slang clip] level " << targetLevel << ": " << batch.mTriangleCount
                      << " triangles, " << batch.mCandidates << " candidates, " << batch.mPolygons
                      << " polygons, " << batch.mBatches << " batches\n";
        };
    }

private:
    static constexpr auto capacity = SlangProjection::clipCapacity;
    struct Source { TriangleRef ref; float3 normal; };

    SlangBakeClip(SlangProjection& device, uint32_t depth, uint32_t level, const ClipPhase::PolygonSink& sink)
        : mDevice(device), mDepth(depth), mLevel(level), mScale(1 << (depth - level)), mSink(sink) {
        mInputs.reserve(capacity);
        mSources.reserve(capacity);
        mCells.reserve(capacity);
        mResults.reserve(capacity);
    }

    void add(Triangle& tri, const TriangleRef& ref) {
        ++mTriangleCount;
        uint32_t index = capacity;
        if (!mLevel) {
            emit(tri, ref, index, 0, 0, 0);
            return;
        }
        // The CPU traverses a virtual cube, including for rectangular grids. Only
        // its children apply the integer AABB test (the root always clips).
        const int side = 1 << mDepth;
        const int3 lower = glm::max(int3(0), floorToInt3(glm::min(tri.vertices[0], glm::min(tri.vertices[1], tri.vertices[2]))));
        const int3 upper = glm::min(int3(side - 1), floorToInt3(glm::max(tri.vertices[0], glm::max(tri.vertices[1], tri.vertices[2]))));
        if (glm::any(glm::greaterThan(lower, upper))) return;
        visit(tri, ref, index, lower / mScale, upper / mScale, int3(0), 1 << mLevel);
    }

    void visit(Triangle& tri, const TriangleRef& ref, uint32_t& index, int3 lo, int3 hi, int3 origin, int side) {
        const int3 extent = hi - lo + 1;
        if (uint64_t(extent.x) * extent.y * extent.z <= 128) {
            for (int z = lo.z; z <= hi.z; ++z)
                for (int y = lo.y; y <= hi.y; ++y)
                    for (int x = lo.x; x <= hi.x; ++x)
                        emit(tri, ref, index, x, y, z);
            return;
        }
        // Thin diagonal geometry can cover a cubic number of AABB candidates.
        // Reject large empty octants before streaming fine cells to the device.
        const float3 minPoint(origin * mScale);
        auto poly = VoxelizationUtility::BoxClipTriangle(minPoint, minPoint + float(side * mScale), tri);
        if (poly.count < 3 || poly.calcArea() <= 1e-8f) return;
        const int half = side / 2;
        for (int c = 0; c < 8; ++c) {
            const int3 child = origin + int3(c & 1, (c >> 1) & 1, c >> 2) * half;
            const auto childLo = glm::max(lo, child);
            const auto childHi = glm::min(hi, child + half - 1);
            if (glm::all(glm::lessThanEqual(childLo, childHi)))
                visit(tri, ref, index, childLo, childHi, child, half);
        }
    }

    void emit(const Triangle& tri, const TriangleRef& ref, uint32_t& index, uint32_t x, uint32_t y, uint32_t z) {
        if (mCells.size() == capacity) {
            flush();
            index = capacity;
        }
        if (index == capacity) {
            index = static_cast<uint32_t>(mInputs.size());
            auto& input = mInputs.emplace_back();
            for (uint32_t i = 0; i < 3; ++i)
                for (uint32_t a = 0; a < 3; ++a)
                    input.vertices[i][a] = tri.vertices[i][a];
            mSources.push_back({ref, {tri.TBN[0].z, tri.TBN[1].z, tri.TBN[2].z}});
        }
        mCells.push_back({index, x, y, z});
    }

    void flush() {
        if (mCells.empty()) return;
        mResults.resize(mCells.size());
        mDevice.computeClip(mInputs, mCells, mDepth, mLevel, mResults);
        static_assert(MAX_VERTEX_COUNT == 6);
        for (size_t i = 0; i < mCells.size(); ++i) {
            const auto& hit = mResults[i];
            if (!hit.vertexCount) continue;
            if (hit.vertexCount < 3 || hit.vertexCount > MAX_VERTEX_COUNT)
                throw std::runtime_error("Invalid vertex count returned by Slang triangle clipping.");
            const auto& cell = mCells[i];
            const auto& src = mSources[cell.triangleIndex];
            Polygon poly;
            poly.triRef = src.ref;
            poly.normal = src.normal;
            poly.count = hit.vertexCount;
            for (uint32_t v = 0; v < poly.count; ++v)
                poly.vertices[v] = float3(hit.vertices[v][0], hit.vertices[v][1], hit.vertices[v][2]);
            mSink(int3(cell.x, cell.y, cell.z), poly);
            ++mPolygons;
        }
        mCandidates += mCells.size();
        ++mBatches;
        mInputs.clear();
        mSources.clear();
        mCells.clear();
    }

    SlangProjection& mDevice;
    uint32_t mDepth, mLevel;
    int mScale;
    const ClipPhase::PolygonSink& mSink;
    std::vector<SlangClipTriangle> mInputs;
    std::vector<Source> mSources;
    std::vector<SlangClipCell> mCells;
    std::vector<SlangClipPolygon> mResults;
    uint64_t mTriangleCount = 0, mCandidates = 0, mPolygons = 0, mBatches = 0;
};
