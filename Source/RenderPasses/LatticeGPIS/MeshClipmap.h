#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include <chrono>
#include <functional>

class MeshDistanceField;
class GPISOctree;

/** Nested, camera-following node grids. Level 0 is finest; the last level covers the entire mesh. */
class MeshClipmap
{
public:
    ~MeshClipmap();
    MeshClipmap(Falcor::ref<Falcor::Device> device, std::shared_ptr<const MeshDistanceField> mesh,
                uint32_t resolution, uint32_t levelCount, float padding = 0.f);
    MeshClipmap(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path,
                uint32_t resolution, uint32_t levelCount, float padding = 0.f);
    // Use the same toroidal cache for a scalar grid with a known, aligned root.
    // Nodes are relative to the root corner, measured in the requested level's units.
    using RowSampler = std::function<void(int level, Falcor::int3 node, int count, float* dst)>;
    MeshClipmap(Falcor::ref<Falcor::Device> device, uint32_t resolution, uint32_t levelCount,
                float coarseSpacing, RowSampler sampler);
    // Sample all four channels at the same world-space nodes and upload them together.
    using FieldRowSampler = std::function<void(Falcor::float3 rowOrigin, float spacing, int firstX, int count, Falcor::float4* dst)>;
    MeshClipmap(Falcor::ref<Falcor::Device> device, uint32_t resolution, uint32_t levelCount,
                const Falcor::AABB& worldBounds, FieldRowSampler sampler);

    // A positive sampling budget spreads spatial updates over frames. Returns true when the visible grid changes.
    bool update(Falcor::RenderContext* context, Falcor::float3 cameraPosition, double budgetMs = 0.0, float fieldBandSigma = 0.f);
    void bind(const Falcor::ShaderVar& var) const;
    void bindNodeBounds(Falcor::RenderContext* context, const Falcor::ShaderVar& root, float spacing, float radiusInEll);
    Falcor::AABB getBounds() const { return mBounds; }
    Falcor::AABB getMeshBounds() const;
    float getFinestSpacing() const { return mLevels.front().spacing; }
    float getFinestActiveSpacing() const;
    uint64_t getUpdatedVoxelCount() const { return mUpdatedVoxels; }
    uint32_t getOctreeNodeCount() const;
    uint32_t getActiveLevelCount() const { return uint32_t(mLevels.size()) - mFirstLevel; }

private:
    struct Region
    {
        Falcor::int3 lower, upper;
    };

    struct Level
    {
        Falcor::int3 origin = Falcor::int3(0); ///< Absolute node indices relative to the root's lower corner, in this level's units.
        Falcor::int3 ringOffset = Falcor::int3(0); ///< Physical texel coordinates of the logical lower corner.
        float spacing = 0.f;
        bool valid = false;
        bool boundsDirty = true;
        std::vector<Region> dirtyRegions;
        size_t regionIndex = 0;
        int nextRow = 0;
    };

    struct FrameBudget
    {
        std::chrono::steady_clock::time_point start;
        double milliseconds;
        bool exhausted() const;
    };

    MeshClipmap(Falcor::ref<Falcor::Device> device, const MeshClipmap& spatialField);
    bool childOrigin(const Level& parent, Falcor::float3 cameraPosition, Falcor::int3& origin) const;
    void beginUpdate(Level& level, Falcor::int3 origin);
    void advanceUpdate(Falcor::RenderContext* context, int levelIndex, const FrameBudget& budget);
    void initialize(Falcor::ref<Falcor::Device> device, uint32_t levelCount, float coarseSpacing);
    void initializeWorldGrid(Falcor::ref<Falcor::Device> device, uint32_t levelCount, const Falcor::AABB& bounds, float padding);
    void sampleRows(int levelIndex, const Region& region, int firstRow, int rowCount);
    void upload(Falcor::RenderContext* context);
    void publishOctree(Falcor::RenderContext* context, float fieldBandSigma);

    std::shared_ptr<const MeshDistanceField> mpMesh;
    RowSampler mSampleRow;
    FieldRowSampler mSampleFieldRow;
    Falcor::ref<Falcor::Texture> mpAtlas;
    Falcor::ref<Falcor::ComputePass> mpUploadPass;
    Falcor::ref<Falcor::Buffer> mpDistances, mpRows;
    std::vector<float> mDistances;
    std::vector<Falcor::float4> mFieldValues;
    std::vector<Falcor::uint4> mRows; ///< Destination linear texel, source offset, row length, padding.
    std::vector<Level> mLevels;
    std::unique_ptr<MeshClipmap> mpPreview;
    std::unique_ptr<GPISOctree> mpOctree;
    std::vector<Falcor::int3> mOctreeOrigins;
    Falcor::ref<Falcor::Buffer> mpOctreeNodes;
    Falcor::ref<Falcor::Buffer> mpOctreeEntries;
    Falcor::ref<Falcor::ComputePass> mpBuildOctreeEntries;
    Falcor::ref<Falcor::Buffer> mpNodeBounds;
    Falcor::ref<Falcor::ComputePass> mpBuildNodeBounds;
    float mBoundsSpacing = 0.f, mBoundsRadius = 0.f;
    bool mOctreeUploadPending = false;
    Falcor::AABB mBounds;
    int mResolution;
    uint32_t mFirstLevel = 0;
    uint64_t mUpdatedVoxels = 0;
};
