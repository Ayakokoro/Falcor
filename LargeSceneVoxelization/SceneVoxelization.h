#pragma once
#include "Types.h"
#include "GridData.h"
#include "VoxelData.h"
#include "ABSDF.h"
#include "Ellipsoid.h"
#include "Estimate.h"
#include "TextureSampler.h"
#include "PolygonGenerator.h"
#include "SceneLoader.h"
#include "ClipPhase.h"
#include "MergePhase.h"
#include "AnalyzePhase.h"
#include "OctreeBuilder.h"
#include "../Source/RenderPasses/Voxelization/VoxelizationMetadata.h"
#include <array>
#include <bit>
#include <limits>
#include <vector>
#include <memory>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <string>

enum class LODBuildMode {
    Approximate,
    BruteForce
};

struct VoxelizationConfig {
    bool visibleMaterial = false;
    bool visibilityBitmask = false;
    bool detailedTimings = false;
    uint baseResolution = 512;     // N = 2^D
    uint minResolution = 0;        // When set, each axis uses R or 2R cells.
    uint sampleFrequency = 1024;   // rays per octahedral direction

    // Match Falcor's SceneBuilder::Flags::UseSpecGlossMaterials behavior.
    // FBX/GLTF materials use MetalRough by default; SpecGloss is opt-in.
    bool useSpecGlossMaterials = false;

    // Number of additional coarser levels. LOD 0 is the leaf data;
    // lodLevels=1 additionally generates tree level maxDepth-1, etc.
    uint lodLevels = 0;
    LODBuildMode lodMode = LODBuildMode::Approximate;

    // 0 means unlimited. The default preserves the existing safety limit.
    uint maxPolygonsPerNode = SAFE_PER_NODE_POLYGON_LIMIT;
};

// CPU scene voxelization — instanced loading, single hierarchical clip pass,
// leaf-only polygon storage, bottom-up parent aggregation.
// No tile subdivision — one full octree over the scene.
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
        BakeTiming::Stage stage("Load scene");
        // ---- Phase 0: Load scene (instanced mode: unique meshes + transforms) ----
        std::cout << "Loading (instanced): " << fbxPath << std::endl;
        SceneLoader loader(mConfig.useSpecGlossMaterials);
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

        uint generatedLodLevels = std::min(mConfig.lodLevels, mMaxDepth);
        mGeneratedLodLevels = generatedLodLevels;
        if (mConfig.lodLevels > mMaxDepth)
            std::cout << "  LOD level count clamped from " << mConfig.lodLevels
                      << " to " << mMaxDepth << std::endl;

        if (mConfig.lodMode == LODBuildMode::BruteForce && generatedLodLevels > 0) {
            std::cerr << "Brute-force LOD generation is implemented by the disk-backed "
                      << "pipeline. Remove --in-memory for exact LOD passes." << std::endl;
            return false;
        }

        // ---- Phase 1: Hierarchical clip (leaf-only polygon storage) ----
        stage.next("Clip (in-memory)");
        PolygonGenerator gen(mGrid);
        gen.reset();

        float3 invVoxelSize(1.0f / mGrid.voxelSize.x, 1.0f / mGrid.voxelSize.y, 1.0f / mGrid.voxelSize.z);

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
                    Triangle tri = ClipPhase::makeTriangle(mesh, inst.transform, localTid, mGrid.gridMin, invVoxelSize);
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
        gen.finalizeBFS(mMaxDepth, 0, int3(0, 0, 0), mMaxDepth - generatedLodLevels);
        stage.next("Initialize extensions");
        const size_t firstExtensionNode = initExtensions(gen.mOctreeNodeCounts);

        // ---- Phase 2: Per-node analysis (reverse BFS: leaves first) ----
        stage.next("Analyze + approximate parents (in-memory)");
        std::vector<BakeTiming::Worker> timingWorkers(mConfig.detailedTimings ? 1 : 0);
        auto* timings = mConfig.detailedTimings ? &timingWorkers[0] : nullptr;
        BakeTiming::Scope analyzeTimer(timings ? &timings->wall : nullptr);
        const size_t firstLeaf = gen.mOctreeNodes.size() - gen.mOctreeNodeCounts.back();
        auto batch = mMakeProjectionBatch ? mMakeProjectionBatch() : nullptr;
        const size_t firstBakedNode = gen.mOctreeNodes.size() - gen.gBuffer.size();
        for (size_t nodeIdx = gen.mOctreeNodes.size(); nodeIdx-- > firstBakedNode;) {
            uint level = gen.mBFSOrder[nodeIdx].level;
            VoxelData& vd = gen.gBuffer[gen.mOctreeNodes[nodeIdx].dataIndex];

            if (level == mMaxDepth) {
                // Keep the in-memory path on the same node-analysis code as
                // the disk-backed pipeline and VoxelizationInspector.
                VoxelizationCore::NodeData debugNode;
                debugNode.request.level = level;
                debugNode.request.cell = gen.mBFSOrder[nodeIdx].cellInt;
                debugNode.request.nodeKey = PolygonGenerator::makeNodeKey(
                    level, debugNode.request.cell);
                BakeTiming::Scope copyTimer(timings, BakeTiming::Task::NodeCopy);
                debugNode.polygons = gen.polygonArrays[nodeIdx];
                debugNode.storedPolygonCount =
                    static_cast<uint32_t>(debugNode.polygons.size());
                copyTimer.stop();

                VoxelizationCore::TextureSet debugTextures{
                    mBaseColorTextures,
                    mSpecularTextures,
                    mMetallicTextures,
                    mNormalMapTextures};
                VoxelizationCore::AnalysisContext debugContext{
                    scene, mGrid, mMaxDepth, debugTextures};
                VoxelizationCore::AnalysisOptions debugOptions;
                debugOptions.sampleFrequency = mConfig.sampleFrequency;
                debugOptions.visibleMaterial = mConfig.visibleMaterial || mConfig.visibilityBitmask;
                debugOptions.visibilityBitmask = mConfig.visibilityBitmask;
                debugOptions.timings = timings;
                debugOptions.deferProjectionMaps = batch && batch->deferMaps(debugNode.polygons.size());
                debugOptions.deferVisibleMaterial = debugOptions.deferProjectionMaps && debugOptions.visibleMaterial && batch->gpuVisible;

                const auto debugResult = VoxelizationCore::analyzeNode(
                    debugNode, debugContext, debugOptions);
                if (debugResult.success) {
                    const size_t extensionIndex = nodeIdx - firstExtensionNode;
                    storeBakedNode(debugResult, vd, debugNode,
                                   debugOptions.visibleMaterial ? &mVisibleMaterials[extensionIndex] : nullptr,
                                   debugOptions.visibilityBitmask ? &mVisibilityMasks[extensionIndex] : nullptr, timings,
                                   debugOptions.deferProjectionMaps ? batch.get() : nullptr);
                } else {
                    if (batch || debugOptions.visibleMaterial) throw std::runtime_error(debugResult.error);
                    std::cerr << "  [Analyze] ERROR: " << debugResult.error << std::endl;
                    vd.init();
                }
                // Reverse BFS reaches the first leaf immediately before it starts reading children for LODs.
                if (batch && nodeIdx == firstLeaf)
                    finishProjectionLevel({&batch, 1});
                continue;
#if 0 // Legacy inline leaf analysis; now implemented by VoxelizationCore.

                // ── LEAF: analyze from own polygon data ──
                PolygonRange& range = gen.polygonRangeBuffer[nodeIdx];

                for (uint pi = 0; pi < range.count; pi++) {
                    const Polygon& poly = gen.polygonArrays[nodeIdx][pi];

                    uint localTid   = poly.triRef.triangleID;
                    uint meshID     = poly.triRef.meshID;
                    uint instIdx    = poly.triRef.instanceIdx;
                    const MeshGeometry& mesh = scene.meshes[meshID];
                    uint matID = mesh.materialID;

                    // Reconstruct original triangle in voxel space
                    uint3 localIdx = mesh.triangles[localTid];
                    const glm::mat4& worldM = scene.instances[instIdx].transform;

                    float3 tv0 = localToVoxel(mesh.positions[localIdx.x], worldM, mGrid.gridMin, invVoxelSize);
                    float3 tv1 = localToVoxel(mesh.positions[localIdx.y], worldM, mGrid.gridMin, invVoxelSize);
                    float3 tv2 = localToVoxel(mesh.positions[localIdx.z], worldM, mGrid.gridMin, invVoxelSize);

                    Triangle origTri;
                    origTri.vertices[0] = tv0; origTri.vertices[1] = tv1; origTri.vertices[2] = tv2;
                    origTri.uvs[0] = mesh.texCoords[localIdx.x];
                    origTri.uvs[1] = mesh.texCoords[localIdx.y];
                    origTri.uvs[2] = mesh.texCoords[localIdx.z];
                    origTri.buildTBN();

                    // Polygon centroid
                    float dummy;
                    float3 centroid = poly.calcCentroid(dummy);
                    float3 leafCentroid = centroid * range.nodeScale;

                    // Interpolate UV on polygon vertices
                    float2 polyUVs[MAX_VERTEX_COUNT];
                    for (uint vi = 0; vi < poly.count; vi++) {
                        float3 leafVertex = poly.vertices[vi] * range.nodeScale;
                        polyUVs[vi] = origTri.lerpUV(leafVertex);
                    }
                    float2 uvCenter(0);
                    for (uint vi = 0; vi < poly.count; vi++)
                        uvCenter += polyUVs[vi];
                    uvCenter /= (float)poly.count;

                    float uvArea = 0;
                    for (uint vi = 0; vi < poly.count; vi++) {
                        const float2& a = polyUVs[vi];
                        const float2& b = polyUVs[(vi + 1) % poly.count];
                        uvArea += a.x * b.y - a.y * b.x;
                    }
                    uvArea = 0.5f * std::abs(uvArea);

                    // Interpolate normal
                    float3 bary = origTri.barycentricCoordinates(leafCentroid);
                    float3 n0 = transformNormal(mesh.normals[localIdx.x], worldM);
                    float3 n1 = transformNormal(mesh.normals[localIdx.y], worldM);
                    float3 n2 = transformNormal(mesh.normals[localIdx.z], worldM);
                    float3 interpolatedNormal = safeNormalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);

                    // Sample textures
                    const MaterialData& mat = scene.materials[matID];
                    float4 baseColorVal = float4(mat.baseColor, 1.0f);

                    // --- Roughness + Metallic ---
                    float roughnessVal = mat.specular.g;
                    float metallicVal  = mat.specular.b;

                    if (mat.isSpecGloss)
                    {
                        // SpecGloss: specular texture is RGB spec color + A gloss
                        float4 sgVal = mat.specular;
                        if (matID < mSpecularTextures.size() && mSpecularTextures[matID].width > 0) {
                            sgVal = sampleTextureArea(mSpecularTextures[matID], uvCenter, uvArea,
                                                       float4(mat.specular.x, 1.0f, 0.0f, sgVal.w));
                        }
                        float specLum = sgVal.x * 0.2126f + sgVal.y * 0.7152f + sgVal.z * 0.0722f;
                        roughnessVal = 1.0f - sgVal.w;          // gloss → roughness
                        metallicVal  = std::min(specLum * 2.0f, 1.0f);
                    }
                    else
                    {
                        // MetalRough: roughness from specular (ORM) texture G channel
                        if (matID < mSpecularTextures.size() && mSpecularTextures[matID].width > 0) {
                            float4 r = sampleTextureArea(mSpecularTextures[matID], uvCenter, uvArea,
                                                         float4(0.0f, roughnessVal, metallicVal, 1.0f));
                            roughnessVal = r.y;
                            // If no separate metallic texture, use ORM B channel
                            if (matID >= mMetallicTextures.size() || mMetallicTextures[matID].width == 0)
                                metallicVal = r.z;
                        }
                        // Separate metallic texture (FBX Blender PBR) → R channel
                        if (matID < mMetallicTextures.size() && mMetallicTextures[matID].width > 0) {
                            float4 m = sampleTextureArea(mMetallicTextures[matID], uvCenter, uvArea,
                                                         float4(metallicVal, 0.0f, 0.0f, 1.0f));
                            metallicVal = m.x;
                        }
                    }

                    float4 specVal = float4(mat.specular.x, roughnessVal, metallicVal, 1.0f);

                    if (matID < mBaseColorTextures.size() &&
                        mBaseColorTextures[matID].width > 0) {
                        baseColorVal = sampleTextureArea(
                            mBaseColorTextures[matID], uvCenter,
                            uvArea, float4(mat.baseColor, 1.0f));
                    }

                    float3 shadingNormal = interpolatedNormal;
                    if (matID < mNormalMapTextures.size() &&
                        mNormalMapTextures[matID].width > 0) {
                        float4 nm = sampleTextureArea(mNormalMapTextures[matID], uvCenter, uvArea,
                                                      float4(0.5f, 0.5f, 1.0f, 1.0f));
                        float3 tn = safeNormalize(float3(nm.x * 2.0f - 1.0f, nm.y * 2.0f - 1.0f, nm.z * 2.0f - 1.0f));
                        float3 T = float3(origTri.TBN[0].x, origTri.TBN[1].x, origTri.TBN[2].x);
                        float3 B = float3(origTri.TBN[0].y, origTri.TBN[1].y, origTri.TBN[2].y);
                        float3 Ns = float3(origTri.TBN[0].z, origTri.TBN[1].z, origTri.TBN[2].z);
                        shadingNormal = safeNormalize(T * tn.x + B * tn.y + Ns * tn.z);
                    }

                    ABSDFInput input = { float3(baseColorVal), specVal, shadingNormal, poly.calcArea() };
                    vd.ABSDF.accumulate(input);
                }
                vd.ABSDF.normalizeSelf();

                if (vd.isSolid()) {
                    vd.ellipsoid.fit(gen.polygonArrays[nodeIdx], range);

                    computeOctahedralProjectionAreas(
                        vd,
                        range,
                        gen.polygonArrays[nodeIdx],
                        mConfig.sampleFrequency);
                }

#endif
            } else if (mConfig.lodMode == LODBuildMode::Approximate) {
                BakeTiming::Scope parentTimer(timings, BakeTiming::Task::ParentAggregation);
                // ── NON-LEAF: aggregate from children's VoxelData ──
                vd.init();

                const OctreeNode& oct = gen.mOctreeNodes[nodeIdx];
                if (!oct.childMask) continue;

                float rawLobeWeight[LOBE_COUNT] = {};
                float3 rawDiffuse[LOBE_COUNT] = {};
                float3 rawSpecular[LOBE_COUNT] = {};
                float rawRough[LOBE_COUNT] = {};
                float3 rawNormal[LOBE_COUNT] = {};

                {
                    uint childBFS = oct.childBase;
                    for (uint ci = 0; ci < 8; ci++) {
                        if (!(oct.childMask & (1u << ci))) continue;
                        VoxelData& childVd = gen.gBuffer[gen.mOctreeNodes[childBFS].dataIndex];
                        float childArea = childVd.ABSDF.area;

                        vd.ABSDF.area += childArea;

                        for (int li = 0; li < LOBE_COUNT; li++) {
                            float lobeArea = childVd.ABSDF.lobes[li].weight * childArea;
                            if (lobeArea <= 0) continue;

                            rawLobeWeight[li] += lobeArea;
                            rawDiffuse[li]   += childVd.ABSDF.lobes[li].diffuse * lobeArea;
                            rawSpecular[li]  += childVd.ABSDF.lobes[li].specular * lobeArea;
                            rawRough[li]     += childVd.ABSDF.lobes[li].rough * lobeArea;
                            rawNormal[li]    += childVd.ABSDF.lobes[li].normal * lobeArea;
                        }

                        // Approximate LOD: sum the sampled projection-area
                        // functions at corresponding octahedral texels.
                        for (uint32_t i = 0; i < OCTA_COUNT; ++i) {
                            vd.polygonsProjAreaFunc.coefficients[i]  += childVd.polygonsProjAreaFunc.coefficients[i];
                            vd.primitiveProjAreaFunc.coefficients[i] += childVd.primitiveProjAreaFunc.coefficients[i];
                            vd.totalProjAreaFunc.coefficients[i]     += childVd.totalProjAreaFunc.coefficients[i];
                        }

                        childBFS++;
                    }
                }

                for (int li = 0; li < LOBE_COUNT; li++) {
                    if (rawLobeWeight[li] <= 0) continue;
                    vd.ABSDF.lobes[li].diffuse  = rawDiffuse[li] / rawLobeWeight[li];
                    vd.ABSDF.lobes[li].specular = rawSpecular[li] / rawLobeWeight[li];
                    vd.ABSDF.lobes[li].rough    = rawRough[li] / rawLobeWeight[li];
                    vd.ABSDF.lobes[li].normal   = safeNormalize(rawNormal[li]);
                    vd.ABSDF.lobes[li].weight   = rawLobeWeight[li] / vd.ABSDF.area;
                }

                if (!vd.isSolid()) continue;

                // Ellipsoid: approximate from child ellipsoid extreme points
                {
                    std::vector<float3> extPoints;

                    uint childBFS = oct.childBase;
                    for (uint ci = 0; ci < 8; ci++) {
                        if (!(oct.childMask & (1u << ci))) continue;
                        VoxelData& childVd = gen.gBuffer[gen.mOctreeNodes[childBFS].dataIndex];
                        Ellipsoid& childE = childVd.ellipsoid;
                        if (childE.B[0][0] == 0 && childE.B[1][1] == 0 && childE.B[2][2] == 0) {
                            childBFS++; continue;
                        }

                        int3 childCell = gen.mBFSOrder[childBFS].cellInt;
                        float3 childCenter = float3(childCell) + childE.center;

                        float3x3 R;
                        float3 evals;
                        Ellipsoid::eigenSym3_Jacobi(childE.B, R, evals);

                        for (int a = 0; a < 3; a++) {
                            if (evals[a] <= 0) continue;
                            float extent = 1.0f / std::sqrt(evals[a]);
                            float3 dir(R[a].x, R[a].y, R[a].z);

                            float3 p1 = (childCenter + dir * extent) * 0.5f - float3(gen.mBFSOrder[nodeIdx].cellInt);
                            float3 p2 = (childCenter - dir * extent) * 0.5f - float3(gen.mBFSOrder[nodeIdx].cellInt);
                            extPoints.push_back(p1);
                            extPoints.push_back(p2);
                        }

                        childBFS++;
                    }

                    if (extPoints.size() >= 6)
                        vd.ellipsoid.fitFromPoints(extPoints, gen.mBFSOrder[nodeIdx].cellInt);
                }
            }
        }

        analyzeTimer.stop();
        stage.stop();
        if (timings) BakeTiming::reportAnalyze("in-memory + parents", timingWorkers, timings->wall);

        // ---- Phase 3: Write output ----
        stage.next("Write voxel binary + metadata");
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
        if (!writeExtensions(outputPath)) return false;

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

private:
    VoxelizationConfig mConfig;
    BakeProjectionFactory mMakeProjectionBatch;
    ClipPhase::ClipBackend mClipper;
    GridData mGrid;
    uint mMaxDepth = 0;
    uint mGeneratedLodLevels = 0;
    std::vector<VisibleMaterialFile::Data> mVisibleMaterials;
    std::vector<VisibilityMask::Data> mVisibilityMasks;

    uint32_t visibleLodLevels() const {
        // Approximate parents carry only the original material. Exact parents have their own visible bake.
        return mConfig.lodMode == LODBuildMode::BruteForce ? mGeneratedLodLevels : 0;
    }

    size_t initExtensions(const std::vector<uint32_t>& nodeCounts) {
        const size_t first = firstNodeAtLevel(nodeCounts, mMaxDepth - visibleLodLevels());
        const size_t count = firstNodeAtLevel(nodeCounts, uint32_t(nodeCounts.size())) - first;
        mVisibleMaterials.clear(); mVisibilityMasks.clear();
        if (mConfig.visibleMaterial || mConfig.visibilityBitmask) mVisibleMaterials.resize(count);
        if (mConfig.visibilityBitmask) mVisibilityMasks.resize(count);
        return first;
    }

    bool writeExtensions(const std::string& path) {
        try {
            if (!(mConfig.visibleMaterial || mConfig.visibilityBitmask)) {
                // Replacing a main bake also invalidates its optional extensions.
                for (const char* suffix : {".vmat", ".vbm"})
                    if (std::filesystem::is_regular_file(path + suffix)) std::filesystem::remove(path + suffix);
                return true;
            }
            const auto voxel = VisibleMaterialFile::fingerprint(path);
            VisibleMaterialFile::Fingerprint masks;
            if (mConfig.visibilityBitmask) {
                VisibilityMaskFile::write(path + ".vbm", mVisibilityMasks, voxel);
                masks = VisibleMaterialFile::fingerprint(path + ".vbm");
            }
            const uint32_t levels = visibleLodLevels();
            VisibleMaterialFile::write(path + ".vmat", mVisibleMaterials, mMaxDepth, levels,
                voxel, mConfig.visibilityBitmask ? &masks : nullptr);
            std::cout << "Visible material: " << mVisibleMaterials.size() << " records, "
                      << levels << " coarse LODs; masks=" << mConfig.visibilityBitmask << std::endl;
            return true;
        } catch (const std::exception& error) {
            std::cerr << "Extension output failed: " << error.what() << std::endl;
            return false;
        }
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

    // ---- Transform helpers ----

    static inline float3 localToVoxel(const float3& localPos, const glm::mat4& worldM,
                                       const float3& gridMin, const float3& invVoxelSize) {
        glm::vec4 wp = worldM * glm::vec4(localPos, 1.0f);
        return float3(
            (wp.x - gridMin.x) * invVoxelSize.x,
            (wp.y - gridMin.y) * invVoxelSize.y,
            (wp.z - gridMin.z) * invVoxelSize.z
        );
    }

    static inline float3 transformNormal(const float3& localNormal, const glm::mat4& worldM) {
        glm::mat3 rot(worldM);
        glm::vec3 wn = rot * glm::vec3(localNormal.x, localNormal.y, localNormal.z);
        return safeNormalize(float3(wn.x, wn.y, wn.z));
    }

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
        mSpecularTextures.resize(materials.size());
        mMetallicTextures.resize(materials.size());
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
        outGrid.totalPolygonCount = uint32_t(totalPolygons);
        std::ofstream f(outputPath, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open output: " + outputPath);
        f.write(reinterpret_cast<const char*>(&outGrid), sizeof(GridData));
        f.write(reinterpret_cast<const char*>(&mMaxDepth), sizeof(uint32_t));
        f.write(reinterpret_cast<const char*>(nodeCounts.data()), nodeCounts.size() * sizeof(uint32_t));
        f.write(reinterpret_cast<const char*>(nodes.data()), nodes.size() * sizeof(OctreeNode));
        f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(VoxelData));
        f.close();
        if (!f) throw std::runtime_error("Cannot complete voxel output: " + outputPath);

        VoxelizationMetadata::Metadata metadata;
        metadata.version = VoxelizationMetadata::kCurrentVersion;
        metadata.maxDepth = mMaxDepth;
        metadata.generatedLodLevels = mGeneratedLodLevels;
        metadata.projectionEncoding = "octahedral";
        metadata.projectionResolution = OCTA_RES;
        metadata.lodMode = mConfig.lodMode == LODBuildMode::Approximate ? "approximate" : "brute-force";
        metadata.producer = "LargeSceneVoxelization";
        metadata.totalNodes = nodes.size();
        if (!VoxelizationMetadata::write(outputPath, metadata))
            throw std::runtime_error("Cannot complete voxel metadata: " + outputPath);
    }

    // Aggregate the requested parent levels from previously computed children in reverse BFS order.
    static void aggregateParents(OctreeBuilder::OctreeResult& octree) {
        const size_t firstBaked = octree.octreeNodes.size() - octree.gBuffer.size();
        const size_t firstLeaf = octree.octreeNodes.size() - octree.levelNodeCounts.back();
        for (size_t nodeIdx = firstLeaf; nodeIdx-- > firstBaked;) {
            const OctreeNode& oct = octree.octreeNodes[nodeIdx];
            VoxelData& vd = octree.gBuffer[oct.dataIndex];
            vd.init();
            if (!oct.childMask) continue;

            float rawLobeWeight[LOBE_COUNT] = {};
            float3 rawDiffuse[LOBE_COUNT] = {};
            float3 rawSpecular[LOBE_COUNT] = {};
            float rawRough[LOBE_COUNT] = {};
            float3 rawNormal[LOBE_COUNT] = {};

            {
                uint32_t childBFS = oct.childBase;
                for (uint32_t ci = 0; ci < 8; ci++) {
                    if (!(oct.childMask & (1u << ci))) continue;
                    VoxelData& childVd = octree.gBuffer[octree.octreeNodes[childBFS].dataIndex];
                    float childArea = childVd.ABSDF.area;

                    vd.ABSDF.area += childArea;

                    for (int li = 0; li < LOBE_COUNT; li++) {
                        float lobeArea = childVd.ABSDF.lobes[li].weight * childArea;
                        if (lobeArea <= 0) continue;

                        rawLobeWeight[li] += lobeArea;
                        rawDiffuse[li]   += childVd.ABSDF.lobes[li].diffuse * lobeArea;
                        rawSpecular[li]  += childVd.ABSDF.lobes[li].specular * lobeArea;
                        rawRough[li]     += childVd.ABSDF.lobes[li].rough * lobeArea;
                        rawNormal[li]    += childVd.ABSDF.lobes[li].normal * lobeArea;
                    }

                    for (uint32_t i = 0; i < OCTA_COUNT; ++i) {
                        vd.polygonsProjAreaFunc.coefficients[i]  += childVd.polygonsProjAreaFunc.coefficients[i];
                        vd.primitiveProjAreaFunc.coefficients[i] += childVd.primitiveProjAreaFunc.coefficients[i];
                        vd.totalProjAreaFunc.coefficients[i]     += childVd.totalProjAreaFunc.coefficients[i];
                    }

                    childBFS++;
                }
            }

            for (int li = 0; li < LOBE_COUNT; li++) {
                if (rawLobeWeight[li] <= 0) continue;
                vd.ABSDF.lobes[li].diffuse  = rawDiffuse[li] / rawLobeWeight[li];
                vd.ABSDF.lobes[li].specular = rawSpecular[li] / rawLobeWeight[li];
                vd.ABSDF.lobes[li].rough    = rawRough[li] / rawLobeWeight[li];
                vd.ABSDF.lobes[li].normal   = safeNormalize(rawNormal[li]);
                vd.ABSDF.lobes[li].weight   = rawLobeWeight[li] / vd.ABSDF.area;
            }

            if (!vd.isSolid()) continue;

            // Ellipsoid: approximate from child ellipsoid extreme points
            {
                std::vector<float3> extPoints;

                uint32_t childBFS = oct.childBase;
                for (uint32_t ci = 0; ci < 8; ci++) {
                    if (!(oct.childMask & (1u << ci))) continue;
                    VoxelData& childVd = octree.gBuffer[octree.octreeNodes[childBFS].dataIndex];
                    Ellipsoid& childE = childVd.ellipsoid;
                    if (childE.B[0][0] == 0 && childE.B[1][1] == 0 && childE.B[2][2] == 0) {
                        childBFS++; continue;
                    }

                    int3 childCell = octree.bfsOrder[childBFS].cellInt;
                    float3 childCenter = float3(childCell) + childE.center;

                    float3x3 R;
                    float3 evals;
                    Ellipsoid::eigenSym3_Jacobi(childE.B, R, evals);

                    for (int a = 0; a < 3; a++) {
                        if (evals[a] <= 0) continue;
                        float extent = 1.0f / std::sqrt(evals[a]);
                        float3 dir(R[a].x, R[a].y, R[a].z);

                        float3 p1 = (childCenter + dir * extent) * 0.5f - float3(octree.bfsOrder[nodeIdx].cellInt);
                        float3 p2 = (childCenter - dir * extent) * 0.5f - float3(octree.bfsOrder[nodeIdx].cellInt);
                        extPoints.push_back(p1);
                        extPoints.push_back(p2);
                    }

                    childBFS++;
                }

                if (extPoints.size() >= 6)
                    vd.ellipsoid.fitFromPoints(extPoints, octree.bfsOrder[nodeIdx].cellInt);
            }
        }
    }

};

// ---- processDisk: disk-backed pipeline implementation ----
inline bool SceneVoxelization::processDisk(
    const std::string& fbxPath, const std::string& outputPath)
{
    namespace fs = std::filesystem;
    BakeTiming::Stage stage("Load scene");

    // ---- Phase 0: Load scene (same as in-memory path) ----
    std::cout << "Loading (instanced): " << fbxPath << std::endl;
    SceneLoader loader(mConfig.useSpecGlossMaterials);
    InstancedScene scene;
    if (!loader.loadMeshInstances(fbxPath, scene)) {
        std::cerr << "Failed to load: " << loader.getError() << std::endl;
        return false;
    }
    std::cout << "  Unique meshes: " << scene.meshes.size()
              << "  Instances: " << scene.instances.size()
              << "  Materials: " << scene.materials.size() << std::endl;

    stage.next("Grid setup");
    if (!setupGrid(scene)) return false;

    stage.next("Load textures");
    loadTextures(scene.materials);

    uint32_t generatedLodLevels = std::min(mConfig.lodLevels, mMaxDepth);
    mGeneratedLodLevels = generatedLodLevels;
    if (mConfig.lodLevels > mMaxDepth)
        std::cout << "  LOD level count clamped from " << mConfig.lodLevels
                  << " to " << mMaxDepth << std::endl;

    const char* lodModeName =
        mConfig.lodMode == LODBuildMode::Approximate ? "approximate" : "brute-force";
    std::cout << "  LODs: " << generatedLodLevels
              << " additional levels, mode=" << lodModeName << std::endl;

    // ---- Phase 1: Multi-threaded clip → shard files ----
    std::cout << "\n=== Phase 1: Clip ===" << std::endl;
    const uint32_t exactLevels = mConfig.lodMode == LODBuildMode::BruteForce ? generatedLodLevels : 0;
    std::vector<ClipPhase::LevelTarget> targets{{mMaxDepth, "clip"}};
    for (uint32_t lod = 1; lod <= exactLevels; ++lod)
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
        stage.next(exactLevels ? "Clip leaves + exact LODs" : "Clip leaves");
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
    const size_t firstExtensionNode = initExtensions(mergeResult.octree->levelNodeCounts);
    std::cout << "\n=== Phase 3: Analyze ===" << std::endl;
    AnalyzePhase::AnalyzeContext actx{
        scene, mGrid, mMaxDepth, mConfig.sampleFrequency,
        mBaseColorTextures, mSpecularTextures, mMetallicTextures, mNormalMapTextures,
        mVisibleMaterials.empty() ? nullptr : &mVisibleMaterials,
        mVisibilityMasks.empty() ? nullptr : &mVisibilityMasks,
        firstExtensionNode, mConfig.detailedTimings, mMakeProjectionBatch
    };
    stage.next("Analyze leaves");
    AnalyzePhase::execute(mergeResult, actx, mNumThreads);
    auto& octree = *mergeResult.octree;
    stage.stop();

    // ---- Phase 4: Parent LOD generation ----
    if (mConfig.lodMode == LODBuildMode::Approximate) {
        std::cout << "\n=== Phase 4: Approximate Parent Aggregation ===" << std::endl;
        stage.next("Approximate parent aggregation");
        aggregateParents(octree);
        stage.stop();
    } else if (generatedLodLevels > 0) {
        std::cout << "\n=== Phase 4: Brute-Force Parent LODs ===" << std::endl;

        // Merge and analyze one level at a time against the tree built from leaves.
        for (uint32_t lod = 1; lod <= exactLevels; lod++) {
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
                mConfig.maxPolygonsPerNode);
            lodClipResult = {};

            stage.next("Analyze LOD " + std::to_string(lod));
            if (lodMergeResult.totalNodes > 0) {
                AnalyzePhase::executeNodes(
                    lodMergeResult.nodesIdxPath,
                    lodMergeResult.polygonsDatPath,
                    octree,
                    actx,
                    mNumThreads,
                    "LOD " + std::to_string(lod));
            } else {
                std::cerr << "  [LOD " << lod << "] merge produced no nodes."
                          << std::endl;
            }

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
    stage.next("Write voxel binary + metadata");
    writeOutput(outputPath, octree.octreeNodes, octree.gBuffer, octree.levelNodeCounts,
                mergeResult.totalPolygons, mergeResult.maxPolyPerNode);
    stage.next("Write extensions (including fingerprints)");
    if (!writeExtensions(outputPath)) return false;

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
