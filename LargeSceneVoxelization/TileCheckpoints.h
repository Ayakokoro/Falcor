#pragma once

#include "AnalyzePhase.h"
#include <bit>
#include <filesystem>
#include <fstream>

// A checkpoint covers one disjoint octree subtree, including every baked LOD.
// It contains values in traversal order, never pointers or disk-provided indices.
namespace TileCheckpoints {

struct Stats {
    std::vector<uint64_t> nodes;
    uint64_t polygons = 0;
    uint32_t maxPolygons = 0;
};

inline std::filesystem::path directory(const std::filesystem::path& root,
    const AnalyzePhase::AnalyzeContext& ctx, const OctreeBuilder::OctreeResult& tree,
    uint32_t edge, uint32_t firstLevel, uint32_t cap, uint32_t threads)
{
    if (root.empty()) return {};
    VisibleMaterialFile::Fingerprint hash;
    const auto add = [&](const auto& value) { hash.append(&value, sizeof(value)); };
    const auto addVector = [&](const auto& values) {
        add(values.size());
        hash.append(values.data(), values.size() * sizeof(values[0]));
    };
    // Invalidate on a different build, scene, clipping order, or fitting options.
    add(__DATE__ " " __TIME__);
    add(ctx.grid.gridMin);
    add(ctx.grid.voxelSize);
    add(ctx.grid.voxelCount);
    add(ctx.maxDepth);
    add(ctx.sampleFrequency);
    add(ctx.mirrorNormalSpread);
    add(ctx.visibilityMasks != nullptr);
#if !defined(LSV_MASK_BVH)
    if (ctx.visibilityMasks) add("VBM1-cell-rays-v1");
#endif
    if (ctx.visibilityMasks && VisibilityMask::SampleCount != 32) add(VisibilityMask::SampleCount);
    if (ctx.visibilityMasks && VisibilityMask::Resolution != 4) add(VisibilityMask::Resolution);
    if (ctx.visibilityMasks && VisibilityMask::SelectionOffset) add(VisibilityMask::SelectionOffset);
    if (ctx.projectedAreas) add(ProjectedAreaFile::Header{}.magic);
    add(edge);
    add(firstLevel);
    add(cap);
    add(ClipPhase::workerCount(ctx.scene, threads));
    addVector(tree.octreeNodes);
    addVector(ctx.scene.instances);
    add(ctx.scene.meshes.size());
    for (const auto& mesh : ctx.scene.meshes) {
        add(mesh.materialID);
        addVector(mesh.positions);
        addVector(mesh.normals);
        addVector(mesh.texCoords);
        addVector(mesh.triangles);
    }
    add(ctx.scene.materials.size());
    for (const auto& material : ctx.scene.materials) {
        add(material.baseColor);
        add(material.specular);
        add(material.isSpecGloss);
        add(material.gltfMetalRough);
    }
    for (const auto* maps : {&ctx.baseColorTextures, &ctx.specularTextures, &ctx.metallicTextures, &ctx.normalMapTextures}) {
        add(maps->size());
        for (const auto& map : *maps) {
            add(map.width);
            add(map.height);
            add(map.levels);
            for (const auto& mip : map.mipLevels) addVector(mip);
        }
    }
    const auto path = root / std::to_string(hash.hash);
    std::filesystem::create_directories(path);
    return path;
}

template<typename Visitor>
void visit(const OctreeBuilder::OctreeResult& tree, uint32_t index, uint32_t level, const Visitor& visitor)
{
    const auto& node = tree.octreeNodes.at(index);
    if (node.dataIndex != OctreeNode::NoData) visitor(node.dataIndex, level);
    const uint32_t children = std::popcount(node.childMask);
    for (uint32_t i = 0; i < children; ++i)
        visit(tree, node.childBase + i, level + 1, visitor);
}

inline void save(const std::filesystem::path& path, uint64_t key, const Stats& stats,
                 const OctreeBuilder::OctreeResult& tree, const AnalyzePhase::AnalyzeContext& ctx)
{
    auto pending = path;
    pending += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
    std::ofstream file(pending, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    VisibleMaterialFile::Fingerprint hash;
    const auto write = [&](const auto& value) {
        hash.append(&value, sizeof(value));
        file.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    write(key);
    write(stats.polygons);
    write(stats.maxPolygons);
    visit(tree, tree.findNode(key), PolygonGenerator::levelFromKey(key), [&](uint32_t index, uint32_t) {
        write(tree.gBuffer[index]);
        const auto& view = ctx.visibleMaterials[index];
        if (view.sourceMask > 255) throw std::runtime_error("Incomplete tile material.");
        write(view.sourceMask);
        write(view.area);
        for (int i = 0; i < std::popcount(view.sourceMask); ++i) write(view.lobes[i]);
        if (ctx.visibilityMasks) write(ctx.visibilityMasks->at(index));
        if (ctx.projectedAreas) write(ctx.projectedAreas->at(index));
    });
    file.write(reinterpret_cast<const char*>(&hash.hash), sizeof(hash.hash));
    file.close();
    std::filesystem::rename(pending, path);
}

inline bool restore(const std::filesystem::path& path, uint64_t key, Stats& stats,
                    OctreeBuilder::OctreeResult& tree, const AnalyzePhase::AnalyzeContext& ctx)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    VisibleMaterialFile::Fingerprint hash;
    const auto read = [&](auto& value) {
        if (!file.read(reinterpret_cast<char*>(&value), sizeof(value))) return false;
        hash.append(&value, sizeof(value));
        return true;
    };
    uint64_t storedKey;
    if (!read(storedKey) || storedKey != key || !read(stats.polygons) || !read(stats.maxPolygons)) return false;
    BakedMaterialStore::Writer writer(ctx.visibleMaterials);
    bool valid = true;
    visit(tree, tree.findNode(key), PolygonGenerator::levelFromKey(key), [&](uint32_t index, uint32_t level) {
        VisibleMaterialFile::Data material{};
        uint32_t mask;
        if (!valid || !read(tree.gBuffer[index]) || !read(mask) || mask > 255 || !read(material.area)) {
            valid = false;
            return;
        }
        for (uint32_t bits = mask; bits; bits &= bits - 1)
            if (!read(material.lobes[std::countr_zero(bits)])) valid = false;
        if (ctx.visibilityMasks && !read(ctx.visibilityMasks->at(index))) valid = false;
        if (ctx.projectedAreas && !read(ctx.projectedAreas->at(index))) valid = false;
        if (!valid) return;
        material.baked = 1;
        writer.set(index, material);
        ++stats.nodes[level];
    });
    uint64_t checksum;
    return valid && file.read(reinterpret_cast<char*>(&checksum), sizeof(checksum)) &&
           hash.hash == checksum && file.peek() == std::char_traits<char>::eof();
}

} // namespace TileCheckpoints
