#pragma once
#include "Types.h"
#include "GridData.h"
#include "VoxelData.h"
#include "Ellipsoid.h"
#include "Estimate.h"
#include "TextureSampler.h"
#include "PolygonGenerator.h"
#include "SceneLoader.h"
#include "ClipPhase.h"
#include "MergePhase.h"
#include "AnalyzePhase.h"
#include "OctreeBuilder.h"
#include "SpatialClip.h"
#include "TileCheckpoints.h"
#include "../Source/RenderPasses/Voxelization/VoxelizationMetadata.h"
#include <array>
#include <bit>
#include <limits>
#include <vector>
#include <memory>
#include <optional>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <string>
#include <syncstream>

struct ExplicitGridLayout {
    float3 origin{};
    float pitch = 0;
    uint3 counts{};
};

struct VoxelizationConfig {
    bool visibilityBitmask = true;
    bool projectedAreaVisibility = false;
    bool detailedTimings = false;
    uint baseResolution = 512;     // N = 2^D
    uint minResolution = 0;        // When set, each axis uses R or 2R cells.
    std::optional<ExplicitGridLayout> gridLayout;
    uint sampleFrequency = 1024;   // rays per octahedral direction

    // Match Falcor's SceneBuilder::Flags::UseSpecGlossMaterials behavior.
    // FBX/GLTF materials use MetalRough by default; SpecGloss is opt-in.
    bool useSpecGlossMaterials = false;
    std::filesystem::path pbrtAssetRoot;
    bool pbrtDiffuseFallback = false;

    // Number of additional coarser levels. LOD 0 is the leaf data;
    // lodLevels=1 additionally generates tree level maxDepth-1, etc.
    uint lodLevels = 0;
    uint clipTileSize = 0;
    SpatialClip::GridBlock gridBlock;
    uint clipTileWorkers = 1;
    std::filesystem::path tileCheckpoints;

    // 0 means unlimited. The default preserves the existing safety limit.
    uint maxPolygonsPerNode = SAFE_PER_NODE_POLYGON_LIMIT;
    bool mirrorNormalSpread = false;
};

// Each requested LOD is fitted independently from clipped scene polygons.
class SceneVoxelization {
public:
    SceneVoxelization(const VoxelizationConfig& cfg, BakeProjectionFactory projector = {},
                      ClipPhase::ClipBackend clipper = {})
        : mConfig(cfg), mMakeProjectionBatch(std::move(projector)), mClipper(std::move(clipper)) {}

    // ---- Configuration setters for disk-backed pipeline ----
    void setTmpDir(const std::string& dir)   { mTmpDir = dir; }
    void setNumThreads(uint32_t n)          { mNumThreads = n; }
    void setKeepTemp(bool keep)             { mKeepTemp = keep; }

    // In-memory pipeline
    bool process(const std::string& fbxPath, const std::string& outputPath) {
        if (mConfig.lodLevels > 0) return processDisk(fbxPath, outputPath);
        BakeTiming::Stage stage("Load scene");
        // ---- Phase 0: Load scene (instanced mode: unique meshes + transforms) ----
        std::cout << "Loading (instanced): " << fbxPath << std::endl;
        SceneLoader loader(mConfig.useSpecGlossMaterials, mConfig.pbrtAssetRoot, mConfig.pbrtDiffuseFallback);
        InstancedScene scene;
        if (!loader.loadMeshInstances(fbxPath, scene)) {
            std::cerr << "Failed to load: " << loader.getError() << std::endl;
            return false;
        }
        std::cout << "  Unique meshes: " << scene.meshes.size()
                  << "  Instances: " << scene.instances.size()
                  << "  Materials: " << scene.materials.size() << std::endl;

        stage.next("Grid setup");
        // Compute grid from all instances' world-space bounds
        if (!setupGrid(scene)) return false;

        stage.next("Load textures");
        loadTextures(scene.materials);

        mGeneratedLodLevels = 0;

        // ---- Phase 1: Hierarchical clip (leaf-only polygon storage) ----
        stage.next("Clip (in-memory)");
        PolygonGenerator gen(mGrid);
        gen.reset();

        float3 invVoxelSize(1.0f / mGrid.voxelSize.x, 1.0f / mGrid.voxelSize.y, 1.0f / mGrid.voxelSize.z);
        const float3 clipMax = ClipPhase::lastCellInterior(mGrid);

        if (mClipper) {
            // BFS also retains occupied interior nodes whose children all failed
            // the area cutoff. Test each level so these nodes survive on the GPU path.
            for (uint level = 0; level <= mMaxDepth; ++level) {
                mClipper(scene, mGrid, mMaxDepth, level, 1, [&](const int3& cell, const Polygon& poly) {
                    const auto key = PolygonGenerator::makeNodeKey(level, cell);
                    gen.mOccupiedNodes.insert(key);
                    if (level == mMaxDepth) {
                        auto& polys = gen.mNodePolygonMap[key];
                        if (!mConfig.maxPolygonsPerNode || polys.size() < mConfig.maxPolygonsPerNode)
                            polys.push_back(poly);
                    }
                });
            }
        } else {
            for (uint instIdx = 0; instIdx < scene.instances.size(); ++instIdx) {
                const auto& inst = scene.instances[instIdx];
                const auto& mesh = scene.meshes[inst.meshID];
                for (uint localTid = 0; localTid < mesh.triangles.size(); ++localTid) {
                    Triangle tri = ClipPhase::makeTriangle(mesh, inst.transform, localTid, mGrid.gridMin, invVoxelSize, clipMax);
                    clipHierarchical(inst.meshID, mesh.materialID, localTid, instIdx,
                                     tri, tri.calcAABBInt(), int3(0), 0, mMaxDepth, gen,
                                     mConfig.maxPolygonsPerNode);
                }
            }
        }

        // ---- mem: after clip (before BFS, mNodePolygonMap has leaf entries) ----
        {
            uint totalPoly = 0, maxPolyPerNode = 0, nonEmptyNodes = 0;
            for (auto& kv : gen.mNodePolygonMap) {
                uint n = (uint)kv.second.size();
                totalPoly += n;
                maxPolyPerNode = std::max(maxPolyPerNode, n);
                if (n > 0) nonEmptyNodes++;
            }
            std::cout << "  [Mem] after-clip: leafNodes=" << gen.mNodePolygonMap.size()
                      << " totalPoly=" << totalPoly
                      << " maxPolyPerNode=" << maxPolyPerNode << std::endl;
        }

        stage.next("Build octree (in-memory)");
        gen.finalizeBFS(mMaxDepth, 0, int3(0, 0, 0), mMaxDepth);
        stage.next("Initialize extensions");
        initExtensions(gen.gBuffer.size());

        stage.next("Analyze leaves (in-memory)");
        std::vector<BakeTiming::Worker> timingWorkers(mConfig.detailedTimings ? 1 : 0);
        auto* timings = mConfig.detailedTimings ? &timingWorkers[0] : nullptr;
        BakeTiming::Scope analyzeTimer(timings ? &timings->wall : nullptr);
        const size_t firstLeaf = gen.mOctreeNodes.size() - gen.mOctreeNodeCounts.back();
        auto batch = mMakeProjectionBatch ? mMakeProjectionBatch() : nullptr;
        BakedMaterialStore::Writer materialWriter(mVisibleMaterials);
        for (size_t nodeIdx = gen.mOctreeNodes.size(); nodeIdx-- > firstLeaf;) {
            const uint32_t dataIndex = gen.mOctreeNodes[nodeIdx].dataIndex;
            VoxelizationCore::NodeData node;
            node.request.level = mMaxDepth;
            node.request.cell = gen.mBFSOrder[nodeIdx].cellInt;
            node.request.nodeKey = PolygonGenerator::makeNodeKey(
                mMaxDepth, node.request.cell);
            BakeTiming::Scope copyTimer(timings, BakeTiming::Task::NodeCopy);
            node.polygons = gen.polygonArrays[nodeIdx];
            node.storedPolygonCount =
                static_cast<uint32_t>(node.polygons.size());
            copyTimer.stop();

            VoxelizationCore::TextureSet textures{
                mBaseColorTextures,
                mSpecularTextures,
                mMetallicTextures,
                mNormalMapTextures};
            VoxelizationCore::AnalysisContext context{
                scene, mGrid, mMaxDepth, textures};
            VoxelizationCore::AnalysisOptions options;
            options.sampleFrequency = mConfig.sampleFrequency;
            options.visibilityBitmask = mConfig.visibilityBitmask;
            options.mirrorNormalSpread = mConfig.mirrorNormalSpread;
            options.timings = timings;
            options.deferProjectionMaps = batch && batch->deferMaps(node.polygons.size());
            options.deferVisibleMaterial = options.deferProjectionMaps && batch->gpuVisible;

            const auto result = VoxelizationCore::analyzeNode(
                node, context, options);
            if (!result.success) throw std::runtime_error(result.error);
            storeBakedNode(result, gen.gBuffer[dataIndex], node, {materialWriter, dataIndex},
                           mConfig.visibilityBitmask ? &mVisibilityMasks[dataIndex] : nullptr, timings,
                           options.deferProjectionMaps ? batch.get() : nullptr,
                           mConfig.projectedAreaVisibility ? &mProjectedAreas.at(dataIndex) : nullptr);
        }
        if (batch) finishProjectionLevel({&batch, 1});

        analyzeTimer.stop();
        stage.stop();
        if (timings) BakeTiming::reportAnalyze("leaves (in-memory)", timingWorkers, timings->wall);

        // ---- Phase 3: Write output ----
        stage.next("Write voxel binary");
        std::cout << "Writing output: " << outputPath << std::endl;
        uint64_t totalPolygons = 0;
        uint32_t maxPolyPerNode = 0;
        for (const auto& polygons : gen.polygonArrays) {
            totalPolygons += polygons.size();
            maxPolyPerNode = std::max(maxPolyPerNode, uint32_t(polygons.size()));
        }
        writeOutput(outputPath, gen.mOctreeNodes, gen.gBuffer, gen.mOctreeNodeCounts,
                    totalPolygons, maxPolyPerNode);
        stage.next("Write extensions (including fingerprints)");
        writeExtensions(outputPath, gen.mOctreeNodes.size());

        // Free polygon data
        stage.next("Cleanup");
        gen.polygonArrays.clear();
        gen.polygonArrays.shrink_to_fit();
        gen.mNodePolygonMap.clear();

        stage.stop();
        std::cout << "Done." << std::endl;
        return true;
    }

    // ---- Disk-backed pipeline ----
    bool processDisk(const std::string& fbxPath, const std::string& outputPath);
    bool processDisk(const InstancedScene& scene, const std::string& outputPath, BakeTiming::Stage& stage);

private:
    bool processSpatial(const InstancedScene& scene, const std::string& outputPath, BakeTiming::Stage& stage);

    VoxelizationConfig mConfig;
    BakeProjectionFactory mMakeProjectionBatch;
    ClipPhase::ClipBackend mClipper;
    GridData mGrid;
    uint mMaxDepth = 0;
    uint mGeneratedLodLevels = 0;
    BakedMaterialStore mVisibleMaterials;
    std::vector<VisibilityMask::Data> mVisibilityMasks;
    std::vector<ProjectedAreaFile::Record> mProjectedAreas;

    void initExtensions(size_t count) {
        mVisibleMaterials.reset(count);
        mVisibilityMasks.assign(mConfig.visibilityBitmask ? count : 0, {});
        mProjectedAreas.assign(mConfig.projectedAreaVisibility ? count : 0, {});
    }

    // Loaded textures: materialID -> texture
    std::vector<Texture2D> mBaseColorTextures;
    std::vector<Texture2D> mSpecularTextures;
    std::vector<Texture2D> mMetallicTextures;
    std::vector<Texture2D> mNormalMapTextures;

    // Disk-backed pipeline configuration
    std::string mTmpDir = "./tmp";
    uint32_t mNumThreads = 0;   // 0 = auto-detect
    bool mKeepTemp = true;      // default: keep temp files

    // ---- Grid setup ----

    static uint3 chooseGridShape(const float3& extent) {
        std::array<int, 3> axes{0, 1, 2};
        std::sort(axes.begin(), axes.end(), [&](int a, int b) { return extent[a] > extent[b]; });

        // Try a cube, then double the longest axis, then the two longest axes.
        // A strict comparison keeps the smaller cell count when volumes tie.
        uint3 shape(1), bestShape(1);
        double bestVolume = std::numeric_limits<double>::infinity();
        for (int doubled = 0; doubled <= 2; ++doubled) {
            if (doubled > 0) shape[axes[doubled - 1]] = 2;
            const float3 lengths = extent / float3(shape);
            const double side = std::max({lengths.x, lengths.y, lengths.z});
            const double volume = (side * shape.x) * (side * shape.y) * (side * shape.z);
            if (volume < bestVolume) {
                bestShape = shape;
                bestVolume = volume;
            }
        }
        return bestShape;
    }

    bool setupGrid(const InstancedScene& scene) {
        if (mConfig.gridLayout) {
            const auto& layout = *mConfig.gridLayout;
            const float3 end = layout.origin + float3(layout.counts) * layout.pitch;
            for (int axis = 0; axis < 3; ++axis) {
                if (!std::isfinite(layout.pitch) || !(layout.pitch > 0.f) ||
                    !std::has_single_bit(layout.counts[axis]) ||
                    layout.counts[axis] > (1u << PolygonGenerator::NODE_KEY_MAX_DEPTH) ||
                    !std::isfinite(layout.origin[axis]) || !std::isfinite(end[axis]) || !(end[axis] > layout.origin[axis])) {
                    std::cerr << "Invalid explicit voxel grid layout.\n";
                    return false;
                }
            }
            // Inputs often publish float32 grid endpoints and a separately rounded pitch.
            const float3 tolerance = 8.f * std::numeric_limits<float>::epsilon() *
                glm::max(glm::max(glm::abs(layout.origin), glm::abs(end)), float3(layout.pitch));
            for (const auto& inst : scene.instances) {
                for (const auto& p : scene.meshes[inst.meshID].positions) {
                    const float3 world(inst.transform * float4(p, 1));
                    if (!glm::all(glm::greaterThanEqual(world, layout.origin - tolerance)) ||
                        !glm::all(glm::lessThanEqual(world, end + tolerance))) {
                        std::cerr << "Explicit grid does not enclose all input geometry.\n";
                        return false;
                    }
                }
            }
            mGrid.gridMin = layout.origin;
            mGrid.voxelSize = float3(layout.pitch);
            mGrid.voxelCount = layout.counts;
            mMaxDepth = std::bit_width(std::max({2u, layout.counts.x, layout.counts.y, layout.counts.z})) - 1;
            return true;
        }
        float3 sceneMin(1e30f), sceneMax(-1e30f);

        for (const auto& inst : scene.instances) {
            const auto& mesh = scene.meshes[inst.meshID];
            float3 corners[8] = {
                float3(mesh.localMin.x, mesh.localMin.y, mesh.localMin.z),
                float3(mesh.localMin.x, mesh.localMin.y, mesh.localMax.z),
                float3(mesh.localMin.x, mesh.localMax.y, mesh.localMin.z),
                float3(mesh.localMin.x, mesh.localMax.y, mesh.localMax.z),
                float3(mesh.localMax.x, mesh.localMin.y, mesh.localMin.z),
                float3(mesh.localMax.x, mesh.localMin.y, mesh.localMax.z),
                float3(mesh.localMax.x, mesh.localMax.y, mesh.localMin.z),
                float3(mesh.localMax.x, mesh.localMax.y, mesh.localMax.z),
            };
            for (int c = 0; c < 8; c++) {
                glm::vec4 wp = inst.transform * glm::vec4(corners[c], 1.0f);
                sceneMin = glm::min(sceneMin, float3(wp.x, wp.y, wp.z));
                sceneMax = glm::max(sceneMax, float3(wp.x, wp.y, wp.z));
            }
        }

        float3 diag_scene = sceneMax - sceneMin;
        float3 diag = diag_scene * 1.02f;
        float3 center = (sceneMin + sceneMax) * 0.5f;

        std::cout << "  [Grid] bounds min=(" << sceneMin.x << "," << sceneMin.y << "," << sceneMin.z
                  << ") max=(" << sceneMax.x << "," << sceneMax.y << "," << sceneMax.z << ")" << std::endl;

        constexpr uint maxResolution = 1u << PolygonGenerator::NODE_KEY_MAX_DEPTH;
        const uint minimum = mConfig.minResolution;
        const uint requested = minimum ? minimum : mConfig.baseResolution;
        if (requested == 0 || requested > maxResolution || (minimum && !std::has_single_bit(minimum))) {
            std::cerr << "Grid resolution must be in [1, " << maxResolution
                      << "], and minimum resolution must be a power of two." << std::endl;
            return false;
        }
        uint3 count(std::bit_ceil(requested));
        if (minimum && minimum < maxResolution) count *= chooseGridShape(diag);

        const float3 cellWidths = diag / float3(count);
        const float spacing = std::max({cellWidths.x, cellWidths.y, cellWidths.z});
        if (!(spacing > 0.f) || !std::isfinite(spacing)) {
            std::cerr << "Cannot voxelize scene bounds with zero or non-finite extent." << std::endl;
            return false;
        }
        mGrid.voxelCount = count;
        mGrid.voxelSize = float3(spacing);
        mGrid.gridMin = center - 0.5f * spacing * float3(count);

        // The renderer visits children of the cubic root, including for a fitted single-cell grid.
        uint rootSize = std::max({count.x, count.y, count.z});
        if (minimum) rootSize = std::max(rootSize, 2u);
        mMaxDepth = std::bit_width(rootSize) - 1;
        std::cout << "Grid: " << count.x << " x " << count.y << " x " << count.z
                  << "  voxelSize=" << spacing << "  maxDepth=" << mMaxDepth << std::endl;
        return true;
    }

    void loadTextures(const std::vector<MaterialData>& materials) {
        mBaseColorTextures.resize(materials.size());
        // A missing or failed map must leave an empty slot on scene reload.
        mSpecularTextures.assign(materials.size(), Texture2D{});
        mMetallicTextures.assign(materials.size(), Texture2D{});
        mNormalMapTextures.resize(materials.size());
        for (size_t i = 0; i < materials.size(); i++) {
            if (!materials[i].texBaseColor.empty())
                mBaseColorTextures[i].load(materials[i].texBaseColor, true);
            if (!materials[i].texSpecular.empty())
                mSpecularTextures[i].load(materials[i].texSpecular);
            if (!materials[i].texMetallic.empty())
                mMetallicTextures[i].load(materials[i].texMetallic);
            if (!materials[i].texNormalMap.empty())
                mNormalMapTextures[i].load(materials[i].texNormalMap);
        }
    }

    // ---- Hierarchical clip (leaf-only polygon storage) ----
    // Exact BoxClipTriangle at every level for correct AABB test.
    // Polygon is stored ONLY at leaf level (direct push to mNodePolygonMap).

    static void clipHierarchical(
        uint meshID, uint materialID, uint triangleID, uint instanceIdx,
        Triangle& tri, const AABBInt& triAABB, const int3& nodeCell,
        uint level, uint maxDepth,
        PolygonGenerator& gen,
        uint maxPolygonsPerNode) {

        uint scale = 1u << (maxDepth - level);
        float3 minPoint = float3(nodeCell) * (float)scale;
        float3 maxPoint = minPoint + float3((float)scale);

        Polygon polygon = VoxelizationUtility::BoxClipTriangle(minPoint, maxPoint, tri);
        if (polygon.count < 3 || polygon.calcArea() <= 1e-8f) return;

        float invScale = 1.0f / (float)scale;
        for (uint vi = 0; vi < polygon.count; vi++)
            polygon.vertices[vi] *= invScale;

        polygon.normal = {tri.TBN[0].z, tri.TBN[1].z, tri.TBN[2].z};
        polygon.triRef.meshID = meshID;
        polygon.triRef.triangleID = triangleID;
        polygon.triRef.materialID = materialID;
        polygon.triRef.instanceIdx = instanceIdx;

        uint64_t nodeKey = PolygonGenerator::makeNodeKey(level, nodeCell);
        gen.mOccupiedNodes.insert(nodeKey);

        if (level == maxDepth) {
            // Leaf: directly push polygon to map
            auto& polys = gen.mNodePolygonMap[nodeKey];
            if (maxPolygonsPerNode == 0 || polys.size() < maxPolygonsPerNode)
                polys.push_back(polygon);
        }

        if (level >= maxDepth) return;

        int childScale = (int)(scale >> 1);
        for (uint ci = 0; ci < 8; ci++) {
            int3 childCell = nodeCell * 2 + int3((int)(ci & 1), (int)((ci >> 1) & 1), (int)((ci >> 2) & 1));
            int3 childMin = childCell * childScale;
            int3 childMax = childMin + childScale - 1;
            if (triAABB.xMax < childMin.x || triAABB.xMin > childMax.x ||
                triAABB.yMax < childMin.y || triAABB.yMin > childMax.y ||
                triAABB.zMax < childMin.z || triAABB.zMin > childMax.z)
                continue;
            clipHierarchical(meshID, materialID, triangleID, instanceIdx, tri, triAABB,
                            childCell, level + 1, maxDepth, gen,
                            maxPolygonsPerNode);
        }
    }

    // ---- Output writer ----

    void writeOutput(const std::string& outputPath,
                     const std::vector<OctreeNode>& nodes,
                     const std::vector<VoxelData>& data,
                     const std::vector<uint32_t>& nodeCounts,
                     uint64_t totalPolygons, uint32_t maxPolyPerNode) const {
        const size_t firstBaked = firstNodeAtLevel(nodeCounts, mMaxDepth - mGeneratedLodLevels);
        if (firstBaked > nodes.size() || data.size() != nodes.size() - firstBaked)
            throw std::runtime_error("Inconsistent octree payload count.");

        std::cout << "  [Output] nodes=" << nodes.size() << " payloads=" << data.size()
                  << " totalPoly=" << totalPolygons << " maxPolyPerNode=" << maxPolyPerNode << std::endl;
        std::cout << "  [Output] per-level:";
        size_t start = 0;
        for (uint32_t level = 0; level <= mMaxDepth; ++level) {
            const size_t end = start + nodeCounts[level];
            if (end > nodes.size()) throw std::runtime_error("Invalid octree level count.");
            std::cout << " L" << level << "=" << nodeCounts[level];
            for (size_t i = start; i < end; ++i) {
                const auto& node = nodes[i];
                const uint32_t expectedIndex = i < firstBaked ? OctreeNode::NoData : uint32_t(i - firstBaked);
                if (node.dataIndex != expectedIndex)
                    throw std::runtime_error("Invalid octree payload index at node " + std::to_string(i));
                if (node.childMask && (level == mMaxDepth || node.childBase < end ||
                    size_t(node.childBase) + countbits(node.childMask) > end + nodeCounts[level + 1]))
                    throw std::runtime_error("Invalid octree child range at node " + std::to_string(i));
            }
            start = end;
        }
        if (start != nodes.size()) throw std::runtime_error("Invalid total octree node count.");
        std::cout << std::endl;

        GridData outGrid = mGrid;
        outGrid.solidVoxelCount = data.size();
        outGrid.maxPolygonCount = maxPolyPerNode;
        // The v4 header's polygon count is a display statistic. Preserve the
        // full count in the bake log and saturate the 32-bit header field.
        outGrid.totalPolygonCount = static_cast<uint32_t>(
            std::min<uint64_t>(totalPolygons, std::numeric_limits<uint32_t>::max()));
        // Publish metadata last so a failed replacement cannot expose mismatched material or masks.
        const auto metaPath = VoxelizationMetadata::sidecarPath(outputPath);
        if (std::filesystem::is_regular_file(metaPath)) std::filesystem::remove(metaPath);
        else if (std::filesystem::exists(metaPath))
            throw std::runtime_error("Invalid voxel metadata destination: " + metaPath.string());
        std::ofstream f(outputPath, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open output: " + outputPath);
        // GridData's alignment gap is part of the v4 fingerprint. Do not serialize stack bytes.
        auto* header = reinterpret_cast<char*>(&outGrid);
        std::fill(header + offsetof(GridData, voxelCount) + sizeof(outGrid.voxelCount),
                  header + offsetof(GridData, solidVoxelCount), char(0));
        f.write(header, sizeof(GridData));
        f.write(reinterpret_cast<const char*>(&mMaxDepth), sizeof(uint32_t));
        f.write(reinterpret_cast<const char*>(nodeCounts.data()), nodeCounts.size() * sizeof(uint32_t));
        f.write(reinterpret_cast<const char*>(nodes.data()), nodes.size() * sizeof(OctreeNode));
        f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(VoxelData));
        f.close();
        if (!f) throw std::runtime_error("Cannot complete voxel output: " + outputPath);
    }

    void writeExtensions(const std::string& outputPath, size_t totalNodes) const {
        const auto voxel = VisibleMaterialFile::fingerprint(outputPath);
        if (mConfig.projectedAreaVisibility) {
            ProjectedAreaFile::write(outputPath + ".vpa", mProjectedAreas, voxel);
            std::cout << "Total projected areas: " << mProjectedAreas.size() << " records in " << outputPath << ".vpa\n";
        } else if (std::filesystem::is_regular_file(outputPath + ".vpa")) {
            std::filesystem::remove(outputPath + ".vpa");
        }
        VisibleMaterialFile::Fingerprint masks;
        if (mConfig.visibilityBitmask) {
            VisibilityMaskFile::write(outputPath + ".vbm", mVisibilityMasks, voxel);
            masks = VisibleMaterialFile::fingerprint(outputPath + ".vbm");
        } else if (std::filesystem::is_regular_file(outputPath + ".vbm")) {
            std::filesystem::remove(outputPath + ".vbm");
        }
        const uint64_t activeLobes = VisibleMaterialFile::writePacked(outputPath + ".vmat", mVisibleMaterials.size(),
            [&](size_t i) { return mVisibleMaterials[i]; }, mMaxDepth, mGeneratedLodLevels,
            voxel, mConfig.visibilityBitmask ? &masks : nullptr, mConfig.mirrorNormalSpread);
        VoxelizationMetadata::Metadata metadata;
        metadata.version = VoxelizationMetadata::kCurrentVersion;
        metadata.maxDepth = mMaxDepth;
        metadata.generatedLodLevels = mGeneratedLodLevels;
        metadata.projectionEncoding = "octahedral";
        metadata.projectionResolution = OCTA_RES;
        metadata.lodMode = "brute-force";
        metadata.producer = "LargeSceneVoxelization";
        metadata.totalNodes = totalNodes;
        if (!VoxelizationMetadata::write(outputPath, metadata))
            throw std::runtime_error("Cannot complete voxel metadata: " + outputPath);
        std::cout << "Visible material: " << mVisibleMaterials.size() << " records, "
                  << activeLobes << " active lobes, "
                  << mGeneratedLodLevels << " coarse LODs; masks=" << mConfig.visibilityBitmask << std::endl;
    }

};

// ---- processDisk: disk-backed pipeline implementation ----
inline bool SceneVoxelization::processDisk(
    const std::string& fbxPath, const std::string& outputPath)
{
    BakeTiming::Stage stage("Load scene");

    // ---- Phase 0: Load scene (same as in-memory path) ----
    std::cout << "Loading (instanced): " << fbxPath << std::endl;
    SceneLoader loader(mConfig.useSpecGlossMaterials, mConfig.pbrtAssetRoot, mConfig.pbrtDiffuseFallback);
    InstancedScene scene;
    if (!loader.loadMeshInstances(fbxPath, scene)) {
        std::cerr << "Failed to load: " << loader.getError() << std::endl;
        return false;
    }
    std::cout << "  Unique meshes: " << scene.meshes.size()
              << "  Instances: " << scene.instances.size()
              << "  Materials: " << scene.materials.size() << std::endl;

    return processDisk(scene, outputPath, stage);
}

inline bool SceneVoxelization::processDisk(
    const InstancedScene& scene, const std::string& outputPath, BakeTiming::Stage& stage)
{
    namespace fs = std::filesystem;
    stage.next("Grid setup");
    if (!setupGrid(scene)) return false;

    stage.next("Load textures");
    loadTextures(scene.materials);

    uint32_t generatedLodLevels = std::min(mConfig.lodLevels, mMaxDepth);
    mGeneratedLodLevels = generatedLodLevels;
    if (mConfig.lodLevels > mMaxDepth)
        std::cout << "  LOD level count clamped from " << mConfig.lodLevels
                  << " to " << mMaxDepth << std::endl;

    std::cout << "  LODs: " << generatedLodLevels << " additional independently baked levels" << std::endl;

    if (mConfig.clipTileSize)
        return processSpatial(scene, outputPath, stage);

    // ---- Phase 1: Multi-threaded clip → shard files ----
    std::cout << "\n=== Phase 1: Clip ===" << std::endl;
    std::vector<ClipPhase::LevelTarget> targets{{mMaxDepth, "clip"}};
    for (uint32_t lod = 1; lod <= generatedLodLevels; ++lod)
        targets.push_back({mMaxDepth - lod, "clip_lod_" + std::to_string(lod)});

    // Coarse CPU shards may wait on disk while finer levels are analyzed.
    // Release any unconsumed shards if a later merge or analysis fails.
    struct PendingShards {
        std::vector<ClipPhase::ClipResult> levels;
        ~PendingShards() {
            for (const auto& level : levels)
                if (!level.shardFiles.empty()) ClipPhase::removeShards(level);
        }
    } pending;
    if (!mClipper) {
        stage.next(generatedLodLevels ? "Clip leaves + exact LODs" : "Clip leaves");
        pending.levels = ClipPhase::executeLevels(scene, mGrid, mMaxDepth, targets,
                                                  mTmpDir, mNumThreads, mConfig.detailedTimings);
    } else {
        pending.levels.resize(targets.size());
    }
    auto clipsFor = [&](uint32_t lod) -> ClipPhase::ClipResult& {
        auto& result = pending.levels.at(lod);
        if (mClipper) {
            stage.next(lod == 0 ? "Clip leaves" : "Clip LOD " + std::to_string(lod));
            const auto& target = targets[lod];
            result = ClipPhase::executeLevel(scene, mGrid, mMaxDepth, target.level, mTmpDir,
                                             mNumThreads, target.phaseName, mConfig.detailedTimings, mClipper);
        }
        return result;
    };
    auto& clipResult = clipsFor(0);
    if (clipResult.shardFiles.empty()) {
        std::cerr << "Clip phase produced no output." << std::endl;
        return false;
    }

    // ---- Phase 2: Merge shards → leaves.idx + polygons.dat + octree ----
    std::cout << "\n=== Phase 2: Merge ===" << std::endl;
    stage.next("Merge leaves + build octree");
    auto mergeResult = MergePhase::execute(
        clipResult, mTmpDir, mMaxDepth, mConfig.maxPolygonsPerNode, mMaxDepth - generatedLodLevels);
    clipResult = {}; // MergePhase has removed this level's shards.
    if (mergeResult.totalLeaves == 0) {
        std::cerr << "Merge phase produced no leaves." << std::endl;
        return false;
    }

    // ---- Phase 3: Stream-based leaf analysis ----
    stage.next("Initialize extensions");
    initExtensions(mergeResult.octree->gBuffer.size());
    std::cout << "\n=== Phase 3: Analyze ===" << std::endl;
    AnalyzePhase::AnalyzeContext actx{
        scene, mGrid, mMaxDepth, mConfig.sampleFrequency,
        mBaseColorTextures, mSpecularTextures, mMetallicTextures, mNormalMapTextures,
        mVisibleMaterials,
        mVisibilityMasks.empty() ? nullptr : &mVisibilityMasks,
        mConfig.detailedTimings, mMakeProjectionBatch, mConfig.mirrorNormalSpread,
        mConfig.projectedAreaVisibility ? &mProjectedAreas : nullptr
    };
    stage.next("Analyze leaves");
    AnalyzePhase::execute(mergeResult, actx, mNumThreads);
    auto& octree = *mergeResult.octree;
    stage.stop();

    // ---- Phase 4: Parent LOD generation ----
    if (generatedLodLevels > 0) {
        std::cout << "\n=== Phase 4: Brute-Force Parent LODs ===" << std::endl;

        // Merge and analyze one level at a time against the tree built from leaves.
        for (uint32_t lod = 1; lod <= generatedLodLevels; lod++) {
            uint32_t targetLevel = targets[lod].level;
            std::string suffix = "lod_" + std::to_string(lod);
            fs::path levelMergeDir = fs::path(mTmpDir) / ("merge_" + suffix);

            std::cout << "\n--- Exact LOD " << lod
                      << " (tree level " << targetLevel << ") ---" << std::endl;

            auto& lodClipResult = clipsFor(lod);

            if (lodClipResult.shardFiles.empty()) {
                std::cerr << "  [LOD " << lod << "] clip produced no shards."
                          << std::endl;
                return false;
            }

            stage.next("Merge LOD " + std::to_string(lod));
            auto lodMergeResult = MergePhase::executeLevel(
                lodClipResult, levelMergeDir, mMaxDepth, targetLevel,
                mConfig.maxPolygonsPerNode, &octree);
            lodClipResult = {};

            stage.next("Analyze LOD " + std::to_string(lod));
            if (lodMergeResult.totalNodes != octree.levelNodeCounts.at(targetLevel))
                throw std::runtime_error("LOD " + std::to_string(lod) + " merge did not cover all occupied octree nodes.");
            AnalyzePhase::executeNodes(
                lodMergeResult.nodesIdxPath,
                lodMergeResult.polygonsDatPath,
                octree,
                actx,
                mNumThreads,
                "LOD " + std::to_string(lod));

            // Polygon files are only needed until this level is analyzed.
            stage.next("Cleanup LOD " + std::to_string(lod));
            if (!mKeepTemp) {
                std::error_code ec;
                fs::remove_all(levelMergeDir, ec);
            }
            stage.stop();
        }
    }

    // ---- Phase 5: Write output ----
    std::cout << "\n=== Phase 5: Write Output ===" << std::endl;
    stage.next("Write voxel binary");
    writeOutput(outputPath, octree.octreeNodes, octree.gBuffer, octree.levelNodeCounts,
                mergeResult.totalPolygons, mergeResult.maxPolyPerNode);
    stage.next("Write extensions (including fingerprints)");
    writeExtensions(outputPath, octree.octreeNodes.size());

    // Clip shards are cleaned by MergePhase. Merge data is kept by default
    // for inspection and removed when --clean is selected.
    stage.next("Cleanup");
    if (!mKeepTemp) {
        std::error_code ec;
        fs::remove_all(fs::path(mTmpDir) / "merge", ec);
    } else {
        std::cout << "Merge data kept in: " << mTmpDir << "/merge" << std::endl;
    }

    stage.stop();
    std::cout << "Done." << std::endl;
    return true;
}

inline bool SceneVoxelization::processSpatial(
    const InstancedScene& scene, const std::string& outputPath, BakeTiming::Stage& stage)
{
    namespace fs = std::filesystem;
    const uint32_t firstLevel = mMaxDepth - mGeneratedLodLevels;
    // Tile boundaries must also be cell boundaries at the coarsest baked level.
    const auto& block = mConfig.gridBlock;
    if (!std::has_single_bit(block.divisions) || block.divisions > (1u << firstLevel) ||
        glm::any(glm::greaterThanEqual(block.index, uint3(block.divisions))))
        throw std::invalid_argument("Invalid block index, or block too small for requested LODs.");
    const uint32_t blockEdge = (1u << mMaxDepth) / block.divisions;
    const uint32_t edge = std::clamp(mConfig.clipTileSize, 1u << mGeneratedLodLevels, blockEdge);
    SpatialClip::Job clipping(scene, mGrid, mMaxDepth, edge, mNumThreads, block);
    stage.next("Bin triangles and instances by clip tile");
    auto tiles = clipping.bin();
    std::cout << "  [Tiles] " << tiles.size() << " candidates, edge=" << edge << " leaf cells\n";

    stage.next("Find occupied leaves");
    std::unordered_set<uint64_t> leaves;
    std::vector<size_t> active;
    for (size_t index = 0; index < tiles.size(); ++index) {
        if (clipping.collectLeaves(tiles[index], leaves)) active.push_back(index);
        else tiles[index].workers.clear();
        if ((index + 1) % 128 == 0 || index + 1 == tiles.size())
            std::cout << "  [Tiles] occupancy " << index + 1 << "/" << tiles.size()
                      << ", " << leaves.size() << " leaves\n";
    }
    if (leaves.empty()) throw std::runtime_error("Spatial clip produced no occupied leaves.");
    stage.next("Build common octree");
    auto octree = OctreeBuilder::buildFromLeafKeys(std::move(leaves), mMaxDepth, firstLevel);
    initExtensions(octree.gBuffer.size());
    const AnalyzePhase::AnalyzeContext context{
        scene, mGrid, mMaxDepth, mConfig.sampleFrequency,
        mBaseColorTextures, mSpecularTextures, mMetallicTextures, mNormalMapTextures,
        mVisibleMaterials, mVisibilityMasks.empty() ? nullptr : &mVisibilityMasks,
        mConfig.detailedTimings, mMakeProjectionBatch, mConfig.mirrorNormalSpread,
        mConfig.projectedAreaVisibility ? &mProjectedAreas : nullptr
    };

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path workRoot = fs::path(mTmpDir) / ("tiles_" + std::to_string(stamp));
    fs::create_directories(mTmpDir);
    if (!fs::create_directory(workRoot))
        throw std::runtime_error("Cannot create tile work directory " + workRoot.string());
    using TileStats = TileCheckpoints::Stats;
    const uint32_t threads = mNumThreads ? mNumThreads : std::max(1u, std::thread::hardware_concurrency());
    const auto checkpoints = TileCheckpoints::directory(mConfig.tileCheckpoints, context, octree,
                                                        edge, firstLevel, mConfig.maxPolygonsPerNode, threads);
    const size_t parallelTiles = std::min({size_t(std::max(1u, mConfig.clipTileWorkers)), size_t(threads), active.size()});
    const uint32_t analysisThreads = std::max(1u, threads / static_cast<uint32_t>(parallelTiles));
    std::vector<TileStats> stats(parallelTiles);
    for (auto& stat : stats) stat.nodes.resize(mMaxDepth + 1);
    std::atomic<size_t> nextTile{0};
    std::atomic<bool> failed{false};
    stage.next("Clip, merge and analyze spatial tiles");
    const auto bakeTile = [&](size_t ordinal, TileStats& stat) {
        auto& tile = tiles[active[ordinal]];
        const auto key = PolygonGenerator::makeNodeKey(tile.tile.level, tile.tile.cell);
        fs::path checkpoint;
        if (!checkpoints.empty()) {
            checkpoint = checkpoints / (std::to_string(key) + ".tile");
            if (TileCheckpoints::restore(checkpoint, key, stat, octree, context)) {
                std::osyncstream(std::cout) << "  [Tiles] restored " << ordinal + 1 << "/" << active.size() << "\n";
                return;
            }
            // A damaged or incomplete record is overwritten by a fresh fit of every LOD.
            stat = TileStats{std::vector<uint64_t>(mMaxDepth + 1)};
        }
        std::osyncstream(std::cout) << "  [Tiles] bake " << ordinal + 1 << "/" << active.size()
                                   << " at (" << tile.tile.cell.x << "," << tile.tile.cell.y << "," << tile.tile.cell.z << ")\n";
        for (uint32_t lod = 0; lod <= mGeneratedLodLevels; ++lod) {
            const uint32_t level = mMaxDepth - lod;
            const std::string suffix = std::to_string(ordinal) + "_lod_" + std::to_string(lod);
            auto clip = clipping.writeTile(tile, level, workRoot / ("clip_" + suffix));
            const auto mergeDir = workRoot / ("merge_" + suffix);
            struct Cleanup {
                const ClipPhase::ClipResult& result;
                const fs::path& mergeDir;
                bool removeMerge;
                bool leaf;
                ~Cleanup() {
                    ClipPhase::removeShards(result);
                    if (!removeMerge) return;
                    std::error_code ignored;
                    fs::remove(mergeDir / (leaf ? "leaves.idx" : "nodes.idx"), ignored);
                    fs::remove(mergeDir / "polygons.dat", ignored);
                    fs::remove(mergeDir, ignored);
                }
            } cleanup{clip, mergeDir, !mKeepTemp, lod == 0};
            const auto merged = MergePhase::executeLevel(clip, mergeDir, mMaxDepth, level,
                                                          mConfig.maxPolygonsPerNode, &octree);
            stat.nodes[level] += merged.totalNodes;
            if (lod == 0) {
                stat.polygons += merged.totalPolygons;
                stat.maxPolygons = std::max(stat.maxPolygons, merged.maxPolyPerNode);
            }
            AnalyzePhase::executeNodes(merged.nodesIdxPath, merged.polygonsDatPath,
                                       octree, context, analysisThreads, "tile LOD " + std::to_string(lod));
        }
        if (!checkpoint.empty()) TileCheckpoints::save(checkpoint, key, stat, octree, context);
    };
    const auto worker = [&](size_t index) {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t ordinal = nextTile.fetch_add(1, std::memory_order_relaxed);
                if (ordinal >= active.size()) return;
                TileStats tileStats{std::vector<uint64_t>(mMaxDepth + 1)};
                bakeTile(ordinal, tileStats);
                tiles[active[ordinal]].workers.clear();
                auto& cumulative = stats[index];
                for (uint32_t level = firstLevel; level <= mMaxDepth; ++level)
                    cumulative.nodes[level] += tileStats.nodes[level];
                cumulative.polygons += tileStats.polygons;
                cumulative.maxPolygons = std::max(cumulative.maxPolygons, tileStats.maxPolygons);
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            throw;
        }
    };
    if (parallelTiles == 1) worker(0);
    else {
        std::vector<std::future<void>> jobs;
        jobs.reserve(parallelTiles);
        for (size_t index = 0; index < parallelTiles; ++index)
            jobs.push_back(std::async(std::launch::async, worker, index));
        for (auto& job : jobs) job.get();
    }
    std::vector<uint64_t> analyzed(mMaxDepth + 1, 0);
    uint64_t totalPolygons = 0;
    uint32_t maxPolygons = 0;
    for (const auto& stat : stats) {
        for (uint32_t level = firstLevel; level <= mMaxDepth; ++level)
            analyzed[level] += stat.nodes[level];
        totalPolygons += stat.polygons;
        maxPolygons = std::max(maxPolygons, stat.maxPolygons);
    }
    for (uint32_t level = firstLevel; level <= mMaxDepth; ++level)
        if (analyzed[level] != octree.levelNodeCounts[level])
            throw std::runtime_error("Tile bake did not cover all occupied nodes at tree level " + std::to_string(level));

    stage.next("Write tiled voxel binary and extensions");
    if (block.divisions > 1) {
        // Only one descendant was retained on each level above this block.
        // Payloads are cell-local, in BFS order, so their indices do not change.
        const uint32_t skip = std::bit_width(block.divisions) - 1;
        for (uint32_t i = 0; i < skip; ++i)
            if (octree.levelNodeCounts[i] != 1 || octree.octreeNodes[i].dataIndex != OctreeNode::NoData)
                throw std::runtime_error("Invalid ancestor of grid block.");
        if (octree.levelNodeCounts[skip] != 1)
            throw std::runtime_error("Expected a single root for the requested grid block.");
        octree.octreeNodes.erase(octree.octreeNodes.begin(), octree.octreeNodes.begin() + skip);
        octree.levelNodeCounts.erase(octree.levelNodeCounts.begin(), octree.levelNodeCounts.begin() + skip);
        for (auto& node : octree.octreeNodes)
            if (node.childMask) node.childBase -= skip;
        octree.maxDepth = mMaxDepth -= skip;
        mGrid.gridMin += float3(block.index * blockEdge) * mGrid.voxelSize;
        mGrid.voxelCount = uint3(blockEdge);
        std::cout << "  [Block] edge=" << blockEdge << " pitch=" << mGrid.voxelSize.x
                  << " maxDepth=" << mMaxDepth << std::endl;
    }
    writeOutput(outputPath, octree.octreeNodes, octree.gBuffer, octree.levelNodeCounts, totalPolygons, maxPolygons);
    writeExtensions(outputPath, octree.octreeNodes.size());
    if (!mKeepTemp) fs::remove(workRoot);
    stage.stop();
    std::cout << "Done." << std::endl;
    return true;
}
