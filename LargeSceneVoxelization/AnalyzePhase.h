#pragma once

#include "Types.h"
#include "VoxelizationCore.h"
#include "PolygonGenerator.h"
#include "OctreeBuilder.h"
#include "MergePhase.h"
#include "BakeProjection.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace AnalyzePhase
{

// Context carrying scene resources used by the all-node voxelization pass.
// The actual node computation lives in VoxelizationCore so the inspector and
// the production pipeline cannot drift apart.
struct AnalyzeContext
{
    const InstancedScene& scene;
    const GridData& grid;
    uint32_t maxDepth;
    uint32_t sampleFrequency;
    const std::vector<Texture2D>& baseColorTextures;
    const std::vector<Texture2D>& specularTextures;
    const std::vector<Texture2D>& metallicTextures;
    const std::vector<Texture2D>& normalMapTextures;
    BakedMaterialStore& visibleMaterials;
    std::vector<VisibilityMask::Data>* visibilityMasks = nullptr;
    bool detailedTimings = false;
    BakeProjectionFactory makeProjectionBatch;
    bool mirrorNormalSpread = false;
    std::vector<ProjectedAreaFile::Record>* projectedAreas = nullptr;
};

inline void analyzeNode(
    OctreeBuilder::OctreeResult& octree,
    uint32_t bfsIndex,
    uint64_t nodeKey,
    std::vector<Polygon> nodePolys,
    const AnalyzeContext& ctx,
    BakedMaterialStore::Writer& materialWriter,
    BakeTiming::Worker* timings = nullptr,
    BakeProjectionBatch* batch = nullptr)
{
    VoxelizationCore::NodeData node;
    node.request.level = PolygonGenerator::levelFromKey(nodeKey);
    node.request.cell = PolygonGenerator::cellFromKey(nodeKey);
    node.request.nodeKey = nodeKey;
    BakeTiming::Scope copyTimer(timings, BakeTiming::Task::NodeCopy);
    node.polygons = std::move(nodePolys);
    node.storedPolygonCount = static_cast<uint32_t>(node.polygons.size());
    copyTimer.stop();

    VoxelizationCore::TextureSet textures{
        ctx.baseColorTextures,
        ctx.specularTextures,
        ctx.metallicTextures,
        ctx.normalMapTextures};
    VoxelizationCore::AnalysisContext analysisContext{
        ctx.scene, ctx.grid, ctx.maxDepth, textures};
    VoxelizationCore::AnalysisOptions options;
    options.sampleFrequency = ctx.sampleFrequency;
    options.visibilityBitmask = ctx.visibilityMasks != nullptr;
    options.mirrorNormalSpread = ctx.mirrorNormalSpread;
    options.timings = timings;
    options.deferProjectionMaps = batch && batch->deferMaps(node.polygons.size());
    options.deferVisibleMaterial = options.deferProjectionMaps && batch->gpuVisible;

    const auto result = VoxelizationCore::analyzeNode(
        node, analysisContext, options);
    if (!result.success) throw std::runtime_error(result.error);
    const uint32_t index = octree.octreeNodes[bfsIndex].dataIndex;
    storeBakedNode(result, octree.gBuffer.at(index), node, {materialWriter, index},
                   ctx.visibilityMasks ? &ctx.visibilityMasks->at(index) : nullptr, timings,
                   options.deferProjectionMaps ? batch : nullptr,
                   ctx.projectedAreas ? &ctx.projectedAreas->at(index) : nullptr);
}

// Analyze a generic node-index file. The leaf path and every exact LOD path
// share the same index/polygon layout; findNode resolves both leaves and
// internal nodes in the one octree built by the leaf merge.
inline void executeNodes(
    const std::filesystem::path& indexPath,
    const std::filesystem::path& polygonsDatPath,
    OctreeBuilder::OctreeResult& octree,
    const AnalyzeContext& ctx,
    uint32_t numThreads = 0,
    const std::string& label = "nodes")
{
    std::ifstream idxIn(indexPath, std::ios::binary);
    if (!idxIn)
    {
        throw std::runtime_error("Cannot open node index: " + indexPath.string());
    }

    PolygonSerializer::NodesIdxHeader idxHdr;
    if (!PolygonSerializer::readNodesIdxHeader(idxIn, idxHdr))
    {
        throw std::runtime_error("Invalid node index: " + indexPath.string());
    }

    std::vector<PolygonSerializer::NodeIndex> nodeIndices;
    PolygonSerializer::readNodeIndices(idxIn, nodeIndices, idxHdr.leafCount);
    idxIn.close();

    const uint64_t totalNodes = nodeIndices.size();
    std::cout << "  [Analyze] " << label << ": " << totalNodes
              << " nodes to process" << std::endl;
    if (totalNodes == 0)
        return;

    if (numThreads == 0)
        numThreads = std::max(1u, std::thread::hardware_concurrency());
    numThreads = std::min(numThreads, static_cast<uint32_t>(totalNodes));

    std::atomic<uint64_t> processed{0};
    std::atomic<uint64_t> skipped{0};
    std::atomic<bool> failed{false};
    std::vector<BakeTiming::Worker> timingWorkers(ctx.detailedTimings ? numThreads : 0);
    // Deferred GPU readbacks can complete after the worker threads join.
    std::vector<BakedMaterialStore::Writer> materialWriters;
    materialWriters.reserve(numThreads);
    for (uint32_t i = 0; i < numThreads; ++i)
        materialWriters.emplace_back(ctx.visibleMaterials);
    std::vector<std::unique_ptr<BakeProjectionBatch>> batches;
    std::vector<std::exception_ptr> projectionErrors;
    if (ctx.makeProjectionBatch) {
        projectionErrors.resize(numThreads);
        for (uint32_t i = 0; i < numThreads; ++i)
            batches.push_back(ctx.makeProjectionBatch());
    }

    auto worker = [&](uint64_t start, uint64_t end, uint32_t threadId) {
        auto* timings = ctx.detailedTimings ? &timingWorkers[threadId] : nullptr;
        auto* batch = batches.empty() ? nullptr : batches[threadId].get();
        BakeTiming::Scope workerTimer(timings ? &timings->wall : nullptr);
        std::ifstream polyIn(polygonsDatPath, std::ios::binary);
        if (!polyIn)
        {
            failed = true;
            std::cerr << "  [Analyze] ERROR: thread " << threadId
                      << " cannot open " << polygonsDatPath << std::endl;
            return;
        }

        uint64_t nextReport = 5000;
        for (uint64_t ni = start; ni < end; ++ni)
        {
            if (batch && failed.load(std::memory_order_relaxed)) return;
            const auto& nodeIndex = nodeIndices[ni];
            BakeTiming::Scope readTimer(timings, BakeTiming::Task::PolygonRead);
            polyIn.seekg(static_cast<std::streamoff>(nodeIndex.dataOffset));
            if (!polyIn)
            {
                std::cerr << "  [Analyze] ERROR: seek to offset "
                          << nodeIndex.dataOffset << " failed (thread "
                          << threadId << ")" << std::endl;
                skipped.fetch_add(1, std::memory_order_relaxed);
                processed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            std::vector<Polygon> nodePolys(nodeIndex.polyCount);
            for (uint32_t pi = 0; pi < nodeIndex.polyCount; ++pi)
            {
                nodePolys[pi].init();
                PolygonSerializer::readPolygon(polyIn, nodePolys[pi]);
            }
            readTimer.stop();

            if (nodePolys.empty())
            {
                skipped.fetch_add(1, std::memory_order_relaxed);
                processed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            const uint32_t bfsIndex = octree.findNode(nodeIndex.nodeKey);
            if (bfsIndex == OctreeNode::NoData)
            {
                std::cerr << "  [Analyze] WARNING: nodeKey " << nodeIndex.nodeKey
                          << " is not present in the octree" << std::endl;
                skipped.fetch_add(1, std::memory_order_relaxed);
                processed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            try {
                if (!polyIn) throw std::runtime_error("Truncated node polygon data.");
                analyzeNode(octree, bfsIndex, nodeIndex.nodeKey, std::move(nodePolys), ctx, materialWriters[threadId], timings, batch);
            } catch (const std::exception& error) {
                failed = true;
                if (batch) {
                    projectionErrors[threadId] = std::current_exception();
                    return;
                }
                std::cerr << "  [Analyze] " << error.what() << std::endl;
            }

            const uint64_t progress =
                processed.fetch_add(1, std::memory_order_relaxed) + 1;
            if (threadId == 0 && progress >= nextReport)
            {
                std::cout << "\r  [Analyze] " << label << ": " << progress
                          << "/" << totalNodes << " nodes ("
                          << (progress * 100 / totalNodes) << "%)" << std::flush;
                nextReport = progress + 5000;
            }
        }
    };

    std::vector<std::thread> threads;
    const uint64_t chunkSize =
        (totalNodes + numThreads - 1) / numThreads;
    const auto workersStart = ctx.detailedTimings ? BakeTiming::Clock::now() : BakeTiming::Clock::time_point{};
    for (uint32_t threadId = 0; threadId < numThreads; ++threadId)
    {
        const uint64_t start = uint64_t(threadId) * chunkSize;
        const uint64_t end = std::min(start + chunkSize, totalNodes);
        if (start >= end)
            break;
        threads.emplace_back(worker, start, end, threadId);
    }
    for (auto& thread : threads)
        thread.join();
    for (const auto& error : projectionErrors)
        if (error) std::rethrow_exception(error);
    if (failed || skipped > 0)
        throw std::runtime_error("Voxel analysis did not complete all nodes.");
    finishProjectionLevel(batches);
    if (ctx.detailedTimings)
    {
        const double workersWall = BakeTiming::secondsSince(workersStart);
        timingWorkers.resize(threads.size());
        std::cout << '\n';
        BakeTiming::reportAnalyze(label, timingWorkers, workersWall);
    }
    std::cout << "\r  [Analyze] " << label << ": " << processed.load()
              << "/" << totalNodes << " nodes (100%)";
    if (skipped.load() > 0)
        std::cout << "  skipped=" << skipped.load();
    std::cout << std::endl;
}

inline void execute(
    const MergePhase::MergeResult& mergeResult,
    const AnalyzeContext& ctx,
    uint32_t numThreads = 0)
{
    if (!mergeResult.octree)
    {
        std::cerr << "  [Analyze] ERROR: merge result has no octree" << std::endl;
        return;
    }

    executeNodes(
        mergeResult.leavesIdxPath,
        mergeResult.polygonsDatPath,
        *mergeResult.octree,
        ctx,
        numThreads,
        "leaves");
}

} // namespace AnalyzePhase

