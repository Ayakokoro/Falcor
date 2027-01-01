#include "RayMarchingPass.h"
#include "TransmissionLeafBricks.h"
#include "VoxelizationMetadata.h"
#include "VisibleShading.slang"
#include "../../../LargeSceneVoxelization/VisibleMaterialFile.h"
#include "../../../LargeSceneVoxelization/ProjectedAreaFile.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include "Utils/Math/FalcorMath.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <limits>
#include <numeric>

namespace
{
const std::string kShaderFile = "RenderPasses/Voxelization/RayMarching.ps.slang";
const std::string kDisplayShaderFile = "RenderPasses/Voxelization/DisplayNDF.ps.slang";
const std::string kOutputColor = "color";
const std::string kBufferCountDefine = "RAY_MARCHING_BUFFER_COUNT";
constexpr size_t kRayMarchingBufferByteLimit = size_t(1) << 30; // 1 GiB per resource.
constexpr uint32_t kWideResolution = 1280;
constexpr std::array<uint32_t, 8> kResolutionPresets{0, 32, 64, 128, 256, 512, 1024, kWideResolution};
constexpr uint32_t kMaterialRayCone = 1;

struct PayloadRange
{
    uint32_t first, count;
};

// Return the disk runs in upload order. Octree child links always stay in the
// original BFS index space. Only dataIndex is rebased to the resident buffers.
std::vector<PayloadRange> remapPayloads(std::vector<OctreeNode>& nodes, bool compact, uint32_t fileRecords,
                                        uint32_t firstStoredNode, uint32_t firstActiveNode)
{
    constexpr uint32_t absent = UINT32_MAX;
    bool contiguous = fileRecords == nodes.size() - firstStoredNode;
    for (uint32_t n = 0; n < nodes.size(); ++n)
    {
        const uint32_t disk = nodes[n].dataIndex;
        if (compact)
            FALCOR_CHECK(disk == (n < firstStoredNode ? absent : n - firstStoredNode), "Invalid compact voxel payload index.");
        else
            FALCOR_CHECK(disk < fileRecords, "Invalid dense voxel payload index.");
        if (n < firstActiveNode)
            nodes[n].dataIndex = absent;
        else if (disk != n - firstStoredNode)
            contiguous = false;
    }

    if (contiguous)
    {
        for (uint32_t n = firstActiveNode; n < nodes.size(); ++n)
            nodes[n].dataIndex = n - firstActiveNode;
        return {{firstActiveNode - firstStoredNode, uint32_t(nodes.size()) - firstActiveNode}};
    }

    // Older dense files may reference payloads out of BFS order or share a
    // payload. Read each referenced record once and preserve those references.
    std::vector<uint32_t> residentIndex(fileRecords, absent);
    for (uint32_t n = firstActiveNode; n < nodes.size(); ++n)
        residentIndex[nodes[n].dataIndex] = 0;
    std::vector<PayloadRange> runs;
    uint32_t residentCount = 0;
    for (uint32_t disk = 0; disk < fileRecords; ++disk)
    {
        if (residentIndex[disk] == absent) continue;
        if (runs.empty() || runs.back().first + runs.back().count != disk) runs.push_back({disk, 0});
        ++runs.back().count;
        residentIndex[disk] = residentCount++;
    }
    for (uint32_t n = firstActiveNode; n < nodes.size(); ++n)
        nodes[n].dataIndex = residentIndex[nodes[n].dataIndex];
    return runs;
}

uint2 outputSizeForPreset(uint32_t preset)
{
    if (preset == kWideResolution) return uint2(1280, 540);
    return preset == 0 ? uint2(1920, 1080) : uint2(preset);
}

inline void buildTBNHost(float3 n, float3& t, float3& b)
{
    float3 up = (std::abs(n.z) < 0.999f) ? float3(0, 0, 1) : float3(1, 0, 0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

// V4 stores geometry only; V2 and V3 embed the same fields between the
// 180-byte four-lobe material and the 64-byte total-projection table.
struct VoxelGeometry
{
    Ellipsoid ellipsoid;
    ProjectionAreaFunc primitiveProjAreaFunc, polygonsProjAreaFunc;
};
static_assert(sizeof(VoxelGeometry) == 176 && std::is_trivially_copyable_v<VoxelGeometry>);
constexpr size_t kLegacyGeometryOffset = 180;
constexpr size_t kLegacyVoxelStride = 420;

PackedVisibleLobe convertVisibleLobe(const VisibleMaterialFile::Lobe& source)
{
    PackedVisibleLobe result{};
    result.weight = source.weight;
    auto& lobe = result.brdf;
    lobe.n = float3(source.normal[0], source.normal[1], source.normal[2]);
    buildTBNHost(lobe.n, lobe.t, lobe.b);
    const float materialRoughness = std::max(source.materialRoughness(), 0.01f);
    const float specularRoughness = std::max(source.specularRoughness(), 0.01f);
    lobe.frostBite.diffuse = float3(source.diffuse[0], source.diffuse[1], source.diffuse[2]);
    lobe.frostBite.rough = materialRoughness;
    lobe.cookTorrence.specular = float3(source.specular[0], source.specular[1], source.specular[2]);
    lobe.cookTorrence.alpha = specularRoughness * specularRoughness;
    const auto spec = lobe.cookTorrence.specular;
    lobe.specularWeight = saturate((20 * (spec.x + spec.y + spec.z) / 3 + 1) / 21.0f);
    return result;
}
static_assert(VISIBLE_LOBE_COUNT == VisibleMaterialFile::LobeCount);
static_assert(sizeof(VisibleMaterialRecord) == 140 && sizeof(PackedVisibleLobe) == 76);
static_assert(sizeof(VoxelSelection) == 48);
static_assert(sizeof(VisibilityMask::Data) == kVisibilityMaskWordsPerRecord * sizeof(uint32_t));
static_assert(kVisibilityMaskResolution == VisibilityMask::Resolution && kVisibilityMaskSampleCount == VisibilityMask::SampleCount);
} // namespace

RayMarchingPass::RayMarchingPass(ref<Device> pDevice, const Properties& props)
    : RenderPass(pDevice), gridData(VoxelizationBase::GlobalGridData)
{
    mpDevice = pDevice;
    mShadowBias100 = 0.01f;
    mMinPdf100 = 0.1f;
    mTransmittanceThreshold100 = 5.f;
    mUseEmissiveLight = false;
    mDebug = false;
    mCheckEllipsoid = true;
    mCheckVisibility = true;
    mCheckCoverage = true;
    mDrawMode = 9;
    mMaxBounce = 0;
    mRenderBackGround = true;
    mClearColor = float3(0);
    mCoverageBlend = 0.0f;
    mSelectedResolution = 0;

    mDisplayNDF = false;
    mSelectedUV = float2(0);
    mSelectedPixel = uint2(0);

    mOptionsChanged = false;
    setProperties(props);
    mFrameIndex = 0;
    selectedFile = 0;

    // A script may preselect a file without reading it. Unattended rendering
    // must explicitly opt in to a single load attempt with autoLoad=true.
    bool autoLoad = false;
    std::filesystem::path voxelScene;
    for (const auto& [key, value] : props)
    {
        if (key == "voxelFile")
        {
            const std::string path = value;
            filePaths = {std::filesystem::path(path)};
        }
        else if (key == "voxelScene")
        {
            const std::string path = value;
            voxelScene = std::filesystem::u8path(path);
        }
        else if (key == "autoLoad") autoLoad = value;
        else if (key == "transmissionBricks") mUseTransmissionBricks = value;
        else if (key == "transmissionRoulette") mTransmissionRoulette = value;
        else if (key == "transmissionRouletteStart") mTransmissionRouletteStart = value;
        else if (key == "transmissionRouletteSurvival") mTransmissionRouletteSurvival = value;
        else if (key == "visibleMaterial")
        {
            const bool enabled = value;
            FALCOR_CHECK(enabled, "The four-lobe material has been retired. Use a voxel bake with a .vmat file.");
        }
        else if (key == "internalVisibilityMode") mInternalVisibilityMode = value;
        else if (key == "maxBounce") mMaxBounce = value;
        else if (key == "reflectionLodMode") mReflectionLodMode = value;
        else if (key == "materialSpreadScale") mMaterialSpreadScale = value;
        else if (key == "drawMode") mDrawMode = value;
        else if (key == "outputResolution") mSelectedResolution = value;
        else if (key == "debug") mDebug = value;
    }
    FALCOR_CHECK(std::find(kResolutionPresets.begin(), kResolutionPresets.end(), mSelectedResolution) != kResolutionPresets.end(),
        "outputResolution must be 0 (1920x1080), 1280 (1280x540), or a square preset: 32, 64, 128, 256, 512, 1024.");
    mOutputResolution = outputSizeForPreset(mSelectedResolution);
    FALCOR_CHECK(mReflectionLodMode <= kMaterialRayCone, "reflectionLodMode must be 0 (inherit hit LOD) or 1 (material ray cone).");
    FALCOR_CHECK(std::isfinite(mMaterialSpreadScale) && mMaterialSpreadScale >= 0.f, "materialSpreadScale must be finite and nonnegative.");
    FALCOR_CHECK(mInternalVisibilityMode >= 1 && mInternalVisibilityMode <= 3,
        "internalVisibilityMode must be 1 (Bitmask), 2 (Off) or 3 (Projected area ratio).");
    FALCOR_CHECK(mDrawMode != 5 && mDrawMode <= static_cast<uint32_t>(ABSDFDrawMode::LODLevel),
        "Unsupported drawMode. Total projected area (5) has been retired.");
    FALCOR_CHECK(mTransmissionRouletteStart >= 1 && mTransmissionRouletteStart <= 1024, "transmissionRouletteStart must be in [1, 1024].");
    FALCOR_CHECK(mTransmissionRouletteSurvival >= 0.01f && mTransmissionRouletteSurvival <= 1.f, "transmissionRouletteSurvival must be in [0.01, 1].");
    if (!voxelScene.empty())
    {
        FALCOR_CHECK(filePaths.empty() && voxelScene.extension() == ".json", "voxelScene expects a JSON manifest and is exclusive with voxelFile.");
        filePaths = {voxelScene};
        mLoadRequested = true;
    }
    else mLoadRequested = autoLoad && !filePaths.empty();

    Sampler::Desc samplerDesc;
    samplerDesc.setFilterMode(TextureFilteringMode::Point, TextureFilteringMode::Point, TextureFilteringMode::Point)
        .setAddressingMode(TextureAddressingMode::Wrap, TextureAddressingMode::Wrap, TextureAddressingMode::Wrap);
    mpPointSampler = mpDevice->createSampler(samplerDesc);

    mpFbo = Fbo::create(mpDevice);
}

Properties RayMarchingPass::getProperties() const
{
    Properties props;
    props["showEnvironmentBackground"] = mRenderBackGround;
    props["outputVoxelFootprint"] = mOutputVoxelFootprint;
    props["lodSwitchThreshold"] = mLodSwitchThreshold;
    props["forcedLOD"] = mForcedLOD;
    props["useSceneMeshes"] = mUseSceneMeshes;
    props["lambertDiffuse"] = mLambertDiffuse;
    props["stochasticTraversal"] = mStochasticTraversal;
    props["stochasticTraversalReference"] = mStochasticTraversalReference;
    props["maxTransmission"] = mMaxTransmission;
    props["coverageBlend"] = mCoverageBlend;
    props["internalVisibilityMode"] = mInternalVisibilityMode;
    props["waterD"] = mWaterD;
    props["waterDistance"] = mWaterDistance;
    props["terrainHeightBlend"] = mTerrainHeightBlend;
    props["terrainBlendOffset"] = mTerrainBlendOffset;
    props["backgroundColor"] = mClearColor;
    return props;
}

void RayMarchingPass::setProperties(const Properties& props)
{
    const bool showEnvironment = props.get("showEnvironmentBackground", mRenderBackGround);
    const bool footprint = props.get("outputVoxelFootprint", mOutputVoxelFootprint);
    const float lodThreshold = props.get("lodSwitchThreshold", mLodSwitchThreshold);
    const int forcedLod = props.get("forcedLOD", mForcedLOD);
    FALCOR_CHECK(lodThreshold >= 1.f && lodThreshold <= 2.f, "lodSwitchThreshold must be in [1, 2] voxels per pixel.");
    FALCOR_CHECK(forcedLod >= -1, "forcedLOD must be -1 (automatic) or a nonnegative level.");
    const bool sceneMeshes = props.get("useSceneMeshes", mUseSceneMeshes);
    const bool lambert = props.get("lambertDiffuse", mLambertDiffuse);
    const bool stochastic = props.get("stochasticTraversal", mStochasticTraversal);
    const bool reference = props.get("stochasticTraversalReference", mStochasticTraversalReference);
    const uint32_t maxTransmission = props.get("maxTransmission", mMaxTransmission);
    FALCOR_CHECK(maxTransmission <= 1024u, "maxTransmission must be in [0, 1024].");
    const float coverageBlend = props.get("coverageBlend", mCoverageBlend);
    FALCOR_CHECK(std::isfinite(coverageBlend) && coverageBlend >= 0.f && coverageBlend <= 1.f, "coverageBlend must be in [0, 1].");
    const bool waterD = props.get("waterD", mWaterD);
    const bool terrainHeightBlend = props.get("terrainHeightBlend", mTerrainHeightBlend);
    const float terrainBlendOffset = props.get("terrainBlendOffset", mTerrainBlendOffset);
    FALCOR_CHECK(std::isfinite(terrainBlendOffset), "terrainBlendOffset must be finite.");
    const float waterDistance = props.get("waterDistance", mWaterDistance);
    FALCOR_CHECK(std::isfinite(waterDistance) && waterDistance > 0.f, "waterDistance must be finite and positive.");
    const uint32_t visibility = props.get("internalVisibilityMode", mInternalVisibilityMode);
    FALCOR_CHECK(visibility >= 1 && visibility <= 3, "Expected internalVisibilityMode 1, 2 or 3.");
    FALCOR_CHECK(visibility != 3 || mGBuffers.empty() || mProjectedAreasAvailable,
        "Projected area ratio requires a .vpa for every grid. Bake with --projected-area-visibility.");
    const float3 color = props.get("backgroundColor", mClearColor);
    FALCOR_CHECK(all(isfinite(color)) && all(color >= float3(0.f)), "backgroundColor must contain three finite, nonnegative linear RGB values.");
    mOptionsChanged |= showEnvironment != mRenderBackGround || any(color != mClearColor);
    mOptionsChanged |= footprint != mOutputVoxelFootprint;
    mOptionsChanged |= lodThreshold != mLodSwitchThreshold || forcedLod != mForcedLOD;
    mLodSwitchThreshold = lodThreshold;
    mForcedLOD = forcedLod;
    mOptionsChanged |= sceneMeshes != mUseSceneMeshes;
    mUseSceneMeshes = sceneMeshes;
    mOptionsChanged |= lambert != mLambertDiffuse;
    mOptionsChanged |= waterD != mWaterD || waterDistance != mWaterDistance;
    mWaterD = waterD;
    mWaterDistance = waterDistance;
    mOptionsChanged |= terrainHeightBlend != mTerrainHeightBlend || terrainBlendOffset != mTerrainBlendOffset;
    mTerrainHeightBlend = terrainHeightBlend;
    mTerrainBlendOffset = terrainBlendOffset;
    mOptionsChanged |= visibility != mInternalVisibilityMode;
    mInternalVisibilityMode = visibility;
    mOptionsChanged |= coverageBlend != mCoverageBlend;
    mCoverageBlend = coverageBlend;
    mOptionsChanged |= stochastic != mStochasticTraversal || reference != mStochasticTraversalReference ||
                       maxTransmission != mMaxTransmission;
    mStochasticTraversal = stochastic;
    mStochasticTraversalReference = reference;
    mMaxTransmission = maxTransmission;
    mLambertDiffuse = lambert;
    mOutputVoxelFootprint = footprint;
    mRenderBackGround = showEnvironment;
    mClearColor = color;
}

RenderPassReflection RayMarchingPass::reflect(const CompileData& compileData)
{
    RenderPassReflection reflector;

    reflector.addOutput(kOutputColor, "Color")
        .bindFlags(ResourceBindFlags::RenderTarget)
        .format(ResourceFormat::RGBA32Float)
        .texture2D(mOutputResolution.x, mOutputResolution.y, 1, 1);
    return reflector;
}

std::vector<uint32_t> RayMarchingPass::readOctreeCounts(std::ifstream& f, size_t& offset, size_t fileSize)
{
    uint32_t maxDepth = 0;
    readFileRange(f, offset, sizeof(uint32_t), &maxDepth, fileSize);
    FALCOR_CHECK(maxDepth <= 23, "Octree exceeds the ray traversal's maximum depth.");
    std::vector<uint32_t> counts(maxDepth + 1);
    readFileRange(f, offset, counts.size() * sizeof(uint32_t), counts.data(), fileSize);
    return counts;
}

void RayMarchingPass::loadGrid(const std::filesystem::path& binaryPath, RenderContext* context, ref<Buffer>& staging, VoxelGridAsset& asset)
{
    GridData gd{};

    std::ifstream f;
    f.open(binaryPath, std::ios::binary | std::ios::ate);
    FALCOR_CHECK(f.is_open(), "Cannot open voxel file: {}", binaryPath.string());
    std::cout << "Reading voxel data from: " << binaryPath << std::endl;
    size_t fileSize = std::filesystem::file_size(binaryPath);
    size_t offset = 0;

    // Read GridData header
    readFileRange(f, offset, sizeof(GridData), &gd, fileSize);

    auto nodeCounts = readOctreeCounts(f, offset, fileSize);
    FALCOR_CHECK(!asset.octree || asset.nodeCounts == nodeCounts, "Octree changed while loading {}", binaryPath.string());
    const auto maxDepth = uint32_t(nodeCounts.size() - 1);

    std::vector<uint32_t> levelStart(nodeCounts.size() + 1, 0);
    for (size_t i = 0; i < nodeCounts.size(); ++i)
    {
        FALCOR_CHECK(nodeCounts[i] <= std::numeric_limits<uint32_t>::max() - levelStart[i], "Octree node count overflow.");
        levelStart[i + 1] = levelStart[i] + nodeCounts[i];
    }
    const uint32_t totalNodes = levelStart.back();

    // CPU files use the Octahedral projection-area layout. Do not fall
    // back to the old SH/legacy layout because VoxelData has changed.
    VoxelizationMetadata::Metadata metadata;
    FALCOR_CHECK(VoxelizationMetadata::read(binaryPath, metadata) &&
        metadata.projectionEncoding == "octahedral" &&
        metadata.projectionResolution == OCTA_RES &&
        metadata.maxDepth == maxDepth &&
        metadata.generatedLodLevels <= maxDepth &&
        (metadata.totalNodes == 0 || metadata.totalNodes == totalNodes),
        "Missing, incompatible or mismatched voxel metadata: {}", VoxelizationMetadata::sidecarPath(binaryPath).string());

    const bool geometryOnly = metadata.version == VoxelizationMetadata::kCurrentVersion;
    const size_t geometryOffset = geometryOnly ? 0 : kLegacyGeometryOffset;
    const size_t fileStride = geometryOnly ? sizeof(VoxelGeometry) : kLegacyVoxelStride;
    const bool compact = metadata.version != VoxelizationMetadata::kDenseVersion;
    const uint32_t availableLODs = metadata.generatedLodLevels;
    const uint32_t firstStoredNode = compact ? levelStart[maxDepth - availableLODs] : 0;
    FALCOR_CHECK(gd.solidVoxelCount <= UINT32_MAX &&
                 (!compact || gd.solidVoxelCount == totalNodes - firstStoredNode), "Invalid voxel payload count.");
    const auto fileRecords = static_cast<uint32_t>(gd.solidVoxelCount);
    FALCOR_CHECK((totalNodes == 0 || nodeCounts.front() == 1) &&
                 fileSize - offset == size_t(totalNodes) * sizeof(OctreeNode) + size_t(fileRecords) * fileStride,
                 "Octree and payload sizes do not match the voxel file.");
    std::vector<OctreeNode> octreeNodes(totalNodes);
    readFileRange(f, offset, octreeNodes.size() * sizeof(OctreeNode), octreeNodes.data(), fileSize);
    const size_t payloadOffset = offset;

    const auto materialPath = binaryPath.string() + ".vmat";
    FALCOR_CHECK(std::filesystem::is_regular_file(materialPath),
        "Missing visible material: {}. Rebake from the source scene with LargeSceneVoxelization.", materialPath);
    const auto fingerprint = VisibleMaterialFile::fingerprint(binaryPath.string());
    VisibleMaterialFile::Reader materialReader(materialPath, maxDepth, fingerprint);
    FALCOR_CHECK(!compact || materialReader.header.lodLevels <= availableLODs, "Visible LODs exceed stored geometry.");
    FALCOR_CHECK(!geometryOnly || materialReader.header.lodLevels == availableLODs, "V4 requires visible material for every baked LOD.");
    const uint32_t visibleLODs = std::min(availableLODs, materialReader.header.lodLevels);
    const uint32_t firstActiveNode = levelStart[maxDepth - visibleLODs];
    const uint32_t visibleRecords = compact ? totalNodes - firstActiveNode : fileRecords;
    FALCOR_CHECK(materialReader.header.nodeCount == visibleRecords, "Mismatched visible-material record count.");
    std::unique_ptr<VisibilityMaskFile::Reader> maskReader;
    if (materialReader.header.maskBytes)
    {
        const auto maskPath = binaryPath.string() + ".vbm";
        materialReader.validateMasks(maskPath);
        maskReader = std::make_unique<VisibilityMaskFile::Reader>(maskPath, visibleRecords, fingerprint);
    }

    static_assert(sizeof(ProjectionAreaFunc) == sizeof(ProjectedAreaFile::Record));
    std::unique_ptr<ProjectedAreaFile::Reader> areaReader;
    const auto areaPath = binaryPath.string() + ".vpa";
    if (std::filesystem::is_regular_file(areaPath))
        areaReader = std::make_unique<ProjectedAreaFile::Reader>(areaPath, visibleRecords, fingerprint);
    const auto payloadRuns = remapPayloads(octreeNodes, compact, fileRecords, firstStoredNode, firstActiveNode);
    uint32_t totalVoxels = 0;
    for (const auto& run : payloadRuns) totalVoxels += run.count;
    std::cout << "Octree: maxDepth=" << maxDepth << ", totalNodes=" << totalNodes
              << ", filePayloads=" << fileRecords << ", residentPayloads=" << totalVoxels << std::endl;

    // DeviceLocal initializers use frame-lifetime upload storage. Loading all
    // prototypes in one frame would keep a second copy of the entire island.
    const auto upload = [&](uint32_t stride, uint32_t count, ResourceBindFlags flags, const void* data,
                            ref<Buffer> buffer = nullptr, size_t destOffset = 0)
    {
        const size_t bytes = size_t(stride) * count;
        if (!buffer) buffer = mpDevice->createStructuredBuffer(stride, count, flags);
        if (bytes < (1u << 20))
        {
            context->updateBuffer(buffer.get(), data, destOffset, bytes);
            return buffer;
        }

        constexpr size_t chunkSize = 64u << 20;
        if (!staging)
            staging = mpDevice->createBuffer(chunkSize, ResourceBindFlags::None, MemoryType::Upload);
        for (size_t offset = 0; offset < bytes; offset += chunkSize)
        {
            const size_t size = std::min(chunkSize, bytes - offset);
            staging->setBlob(static_cast<const std::byte*>(data) + offset, 0, size);
            context->copyBufferRegion(buffer.get(), destOffset + offset, staging.get(), 0, size);
            context->submit(true); // Finish reading the staging buffer before reusing it.
        }
        return buffer;
    };

    // Fully clipped scenes still traverse an empty root and return the background.
    const OctreeNode emptyRoot{};
    asset.octree = upload(
        sizeof(OctreeNode), std::max(1u, totalNodes), ResourceBindFlags::ShaderResource,
        totalNodes ? octreeNodes.data() : &emptyRoot, asset.octree, size_t(asset.nodeBase) * sizeof(OctreeNode)
    );

    ref<Buffer> leafBrickBuffer;
    if (mUseTransmissionBricks)
    {
        const auto bricks = buildLeafBricks(octreeNodes, levelStart, totalVoxels);
        if (!bricks.empty())
        {
            leafBrickBuffer = upload(sizeof(uint3), static_cast<uint32_t>(bricks.size()),
                ResourceBindFlags::ShaderResource, bricks.data());
            std::cout << "Transmission leaf bricks: " << bricks.size() << " (" << bricks.size() * sizeof(uint3) << " bytes)\n";
        }
        else
            std::cout << "Transmission leaf bricks unavailable for this octree; using normal traversal.\n";
    }

    // Each split has its own pool. Bound its worst-case byte offset (eight
    // lobes per node), then allocate only the actual lobes found in the split.
    constexpr size_t materialStride = sizeof(VisibleMaterialRecord);
    constexpr size_t maxBytesPerNode = std::max({materialStride, VISIBLE_LOBE_COUNT * sizeof(PackedVisibleLobe),
        sizeof(Ellipsoid), sizeof(VisibilityMask::Data)});
    constexpr size_t maxElemsPerBuffer = kRayMarchingBufferByteLimit / maxBytesPerNode;

    const size_t splitCount64 = totalVoxels == 0
        ? 1
        : (size_t(totalVoxels) + maxElemsPerBuffer - 1) / maxElemsPerBuffer;
    FALCOR_CHECK(splitCount64 <= std::numeric_limits<uint32_t>::max(), "Too many ray-marching buffer splits.");
    const uint32_t splitCount = static_cast<uint32_t>(splitCount64);

    std::vector<uint32_t> counts(splitCount, 0);
    std::vector<uint32_t> splits(splitCount, 0);
    size_t globalBase = 0;
    for (uint32_t b = 0; b < splitCount; ++b)
    {
        const size_t count = std::min(maxElemsPerBuffer, size_t(totalVoxels) - globalBase);
        counts[b] = static_cast<uint32_t>(count);
        globalBase += count;
        splits[b] = static_cast<uint32_t>(globalBase);
    }

    // Debug: print struct sizes
    std::cout << "diskGeometryStride=" << fileStride
              << " activeMaterialStride=" << materialStride
              << " sizeof(Ellipsoid)=" << sizeof(Ellipsoid) << std::endl;
    std::cout << "RayMarching buffers=" << splitCount
              << ", maxElementsPerBuffer=" << maxElemsPerBuffer
              << ", maxGBufferBytes=" << kRayMarchingBufferByteLimit << std::endl;
    for (uint32_t b = 0; b < splitCount; ++b)
    {
        std::cout << "count[" << b << "]=" << counts[b]
                  << " (" << (size_t(counts[b]) * materialStride / (1024.0 * 1024.0))
                  << " MB gBuffer)" << std::endl;
    }

    std::vector<ref<Buffer>> gBuffers(splitCount);
    std::vector<ref<Buffer>> lobeBuffers(splitCount);
    std::vector<ref<Buffer>> pBuffers(splitCount);
    std::vector<ref<Buffer>> maskBuffers(splitCount);
    std::vector<ref<Buffer>> areaBuffers(splitCount);

    size_t runIndex = 0;
    uint32_t usedInRun = 0;
    for (uint32_t b = 0; b < splitCount; ++b)
    {
        // D3D12 needs a bindable resource even when clipping left this mode with zero payloads.
        const uint32_t allocated = std::max(1u, counts[b]);
        std::vector<VisibleMaterialRecord> visibleChunk(allocated);
        std::vector<PackedVisibleLobe> lobeChunk;
        std::vector<Ellipsoid> pChunk(allocated);
        std::vector<VisibilityMask::Data> maskChunk(maskReader ? allocated : 0);
        std::vector<ProjectedAreaFile::Record> areaChunk(areaReader ? allocated : 1u);
        // Sidecars in a compact bake start at the first visible LOD, which
        // may be finer than the first geometry LOD for approximate bakes.
        const uint32_t visibleBase = compact ? firstActiveNode - firstStoredNode : 0;
        for (uint32_t dst = 0; dst < counts[b];)
        {
            const auto& run = payloadRuns[runIndex];
            const uint32_t disk = run.first + usedInRun;
            // Limit disk scratch even when a contiguous run spans millions of nodes.
            const uint32_t count = std::min({counts[b] - dst, run.count - usedInRun, 32768u});
            std::vector<std::byte> rawGeometry(size_t(count) * fileStride);
            size_t readOffset = payloadOffset + size_t(disk) * fileStride;
            readFileRange(f, readOffset, rawGeometry.size(), rawGeometry.data(), fileSize);
            const auto materials = materialReader.readPacked(disk - visibleBase, count);
            if (areaReader) areaReader->read(disk - visibleBase, count, areaChunk.data() + dst);
            const auto firstLobe = static_cast<uint32_t>(lobeChunk.size());
            for (const auto& source : materials.lobes)
                lobeChunk.push_back(convertVisibleLobe(source));
            if (maskReader)
            {
                const auto masks = maskReader->read(disk - visibleBase, count);
                std::copy(masks.begin(), masks.end(), maskChunk.begin() + dst);
            }
            for (uint32_t j = 0; j < count; ++j)
            {
                const auto& material = materials.records[j];
                if (maskReader)
                    FALCOR_CHECK(maskChunk[dst + j].sourceLobes() == material.sourceMask, "Mask/material lobe order mismatch.");
                VoxelGeometry geometry;
                std::memcpy(&geometry, rawGeometry.data() + size_t(j) * fileStride + geometryOffset, sizeof(geometry));
                pChunk[dst + j] = geometry.ellipsoid;
                visibleChunk[dst + j] = {geometry.primitiveProjAreaFunc, geometry.polygonsProjAreaFunc,
                    material.area, firstLobe + material.firstLobe, material.lobeCount()};
            }
            dst += count;
            usedInRun += count;
            if (usedInRun == run.count) { ++runIndex; usedInRun = 0; }
        }
        areaBuffers[b] = upload(sizeof(ProjectedAreaFile::Record), uint32_t(areaChunk.size()),
            ResourceBindFlags::ShaderResource, areaChunk.data());
        // Keep an explicit zero record bound when no mask was baked.
        const VisibilityMask::Data empty{};
        maskBuffers[b] = upload(sizeof(uint32_t), (maskReader ? allocated : 1u) * VisibilityMask::WordsPerRecord,
            ResourceBindFlags::ShaderResource, maskReader ? maskChunk.data() : &empty);

        std::cout << "Visible lobes[" << b << "]: " << lobeChunk.size()
                  << ", materialBytes=" << (size_t(allocated) * materialStride +
                      std::max(size_t(1), lobeChunk.size()) * sizeof(PackedVisibleLobe)) << std::endl;
        // An all-empty split still needs a bindable descriptor. No material references this element.
        if (lobeChunk.empty()) lobeChunk.emplace_back();
        lobeBuffers[b] = upload(sizeof(PackedVisibleLobe), static_cast<uint32_t>(lobeChunk.size()),
            ResourceBindFlags::ShaderResource, lobeChunk.data());
        const auto flags = ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess;
        gBuffers[b] = upload(materialStride, allocated, flags, visibleChunk.data());
        pBuffers[b] = upload(sizeof(Ellipsoid), allocated, flags, pChunk.data());
        std::cout << "gBuffer[" << b << "]: " << (gBuffers[b] ? "OK" : "NULL!")
                  << " (" << (size_t(counts[b]) * materialStride / (1024.0 * 1024.0)) << " MB)"
                  << std::endl;
        std::cout << "pBuffer[" << b << "]: " << (pBuffers[b] ? "OK" : "NULL!")
                  << " (" << (size_t(counts[b]) * sizeof(Ellipsoid) / (1024.0 * 1024.0)) << " MB)"
                  << std::endl;
    }

    asset.grid = gd;
    asset.formatVersion = metadata.version;
    asset.lodMode = std::move(metadata.lodMode);
    asset.producer = std::move(metadata.producer);
    asset.availableLODs = visibleLODs;
    asset.hasMasks = maskReader != nullptr;
    asset.hasProjectedAreas = areaReader != nullptr;
    asset.projectedAreas = std::move(areaBuffers);
    asset.materials = std::move(gBuffers);
    asset.lobes = std::move(lobeBuffers);
    asset.ellipsoids = std::move(pBuffers);
    asset.masks = std::move(maskBuffers);
    asset.splitEnds = std::move(splits);
    asset.bricks = std::move(leafBrickBuffer);
    asset.firstBrickNode = asset.bricks ? levelStart[maxDepth - 2] : UINT32_MAX;
    asset.nodeCounts = std::move(nodeCounts);
}

void RayMarchingPass::loadSelection(RenderContext* context)
{
    const auto& path = filePaths.at(selectedFile);
    const bool instanced = path.extension() == ".json";
    VoxelSceneManifest manifest;
    if (instanced)
        manifest = VoxelSceneManifest::read(path);
    else
        manifest.prototypes.push_back({path});

    // Release triangle build scratch space before loading the voxel payloads.
    std::unique_ptr<OceanMesh> ocean;
    if (!manifest.oceanDirectory.empty())
        ocean = std::make_unique<OceanMesh>(mpDevice, context, manifest.oceanDirectory, manifest.coastSurfaces, mWaterD);
    std::vector<VoxelGridAsset> assets(manifest.prototypes.size());
    if (assets.size() > 1)
    {
        // Size the pool from the small binary headers. Upload directly into it
        // so the GPU never holds a second copy of all the prototype trees.
        constexpr size_t capacity = kRayMarchingBufferByteLimit / sizeof(OctreeNode);
        uint64_t total = 0;
        for (size_t i = 0; i < assets.size(); ++i)
        {
            const auto& file = manifest.prototypes[i].file;
            std::ifstream f(file, std::ios::binary);
            FALCOR_CHECK(f, "Cannot open voxel file: {}", file.string());
            size_t offset = sizeof(GridData);
            auto& asset = assets[i];
            asset.nodeCounts = readOctreeCounts(f, offset, std::filesystem::file_size(file));
            asset.nodeBase = uint32_t(total);
            total += std::max<uint64_t>(1, std::accumulate(asset.nodeCounts.begin(), asset.nodeCounts.end(), uint64_t(0)));
            if (total > capacity) break;
        }
        if (total <= capacity)
        {
            auto pool = mpDevice->createStructuredBuffer(sizeof(OctreeNode), uint32_t(total), ResourceBindFlags::ShaderResource);
            for (auto& asset : assets) asset.octree = pool;
        }
        else
        {
            // Large scenes retain one separately bound buffer per prototype.
            for (auto& asset : assets) asset.nodeBase = 0;
        }
    }
    ref<Buffer> staging;
    for (size_t i = 0; i < assets.size(); ++i)
        loadGrid(manifest.prototypes[i].file, context, staging, assets[i]);
    auto instances = instanced ? std::make_unique<VoxelInstanceScene>(mpDevice, context, assets, manifest) : nullptr;
    if (!instanced) context->submit(true);

    // Upload and validate the entire selection before replacing any resident resources.
    std::vector<ref<Buffer>> materials, lobes, ellipsoids, masks, projectedAreas;
    std::vector<uint32_t> splitEnds;
    uint32_t maxLod = 0, maxDepth = 0;
    bool anyMasks = false;
    bool allProjectedAreas = true;
    for (const auto& asset : assets)
    {
        const uint32_t base = splitEnds.empty() ? 0 : splitEnds.back();
        FALCOR_CHECK(asset.splitEnds.back() <= UINT32_MAX - base, "Too many voxel scene payloads.");
        for (uint32_t end : asset.splitEnds) splitEnds.push_back(base + end);
        materials.insert(materials.end(), asset.materials.begin(), asset.materials.end());
        lobes.insert(lobes.end(), asset.lobes.begin(), asset.lobes.end());
        ellipsoids.insert(ellipsoids.end(), asset.ellipsoids.begin(), asset.ellipsoids.end());
        masks.insert(masks.end(), asset.masks.begin(), asset.masks.end());
        projectedAreas.insert(projectedAreas.end(), asset.projectedAreas.begin(), asset.projectedAreas.end());
        allProjectedAreas &= asset.hasProjectedAreas;
        anyMasks |= asset.hasMasks;
        maxLod = std::max(maxLod, asset.availableLODs);
        maxDepth = std::max(maxDepth, uint32_t(asset.nodeCounts.size() - 1));
    }
    FALCOR_CHECK(allProjectedAreas || mInternalVisibilityMode != 3 || !mGBuffers.empty(),
        "Projected area ratio requires a .vpa for every grid. Bake with --projected-area-visibility.");
    if (!allProjectedAreas && mInternalVisibilityMode == 3) mInternalVisibilityMode = anyMasks ? 1u : 2u;
    mProjectedAreasAvailable = allProjectedAreas;
    mProjectedAreaBuffers = std::move(projectedAreas);
    const auto& first = assets.front();
    gridData = first.grid;
    if (!instanced) VoxelizationBase::GlobalGridData = gridData;
    mOctreeBuffer = first.octree;
    mLeafBrickBuffer = first.bricks;
    mFirstBrickNode = first.firstBrickNode;
    mOctreeNodeCounts = first.nodeCounts;
    mOctreeMaxDepth = maxDepth;
    mAvailableLODLevels = maxLod;
    mVisibilityMasksAvailable = anyMasks;
    mHasVoxelMetadata = true;
    mVoxelFormatVersion = first.formatVersion;
    mVoxelProducer = first.producer;
    mVoxelLodMode = first.lodMode;
    mGBuffers = std::move(materials);
    mLobeBuffers = std::move(lobes);
    mPBuffers = std::move(ellipsoids);
    mVisibilityMaskBuffers = std::move(masks);
    mGBufferSplits = std::move(splitEnds);
    mBufferCount = uint32_t(mGBufferSplits.size());
    mpVoxelInstances = std::move(instances);
    mpOcean = std::move(ocean);
    mOceanIor = manifest.oceanIor;
    mOceanEnabled = true;
    mExtensionStatus = instanced ? fmt::format("Loaded {} voxel prototypes and {} instances.", assets.size(), manifest.instances.size())
                                : (anyMasks ? "Visible material + paired masks" : "Visible material");
    if (allProjectedAreas) mExtensionStatus += " + projected areas";
    std::cout << mExtensionStatus << std::endl;
    std::cout << "Octree traversal: maxDepth=" << mOctreeMaxDepth << ", stackSlots=" << std::max(1u, mOctreeMaxDepth)
              << ", buffers=" << (mpVoxelInstances ? mpVoxelInstances->octrees.size() : 1) << std::endl;
    if (mpOcean)
        std::cout << "Ocean mesh: " << mpOcean->triangleCount << " triangles, eta=" << (mWaterD ? MoanaWater::kIor : mOceanIor)
                  << (mWaterD ? ", Water D" : "") << std::endl;
    if (mpOcean && mpOcean->coastTriangleCount)
    {
        std::cout << "Coast mesh: " << mpOcean->coastTriangleCount << " triangles, ";
        if (manifest.coastSurfaces.size() == 1)
            std::cout << "albedo=" << ToString(manifest.coastSurfaces.front().albedo) << std::endl;
        else
            std::cout << manifest.coastSurfaces.size() << " surfaces" << std::endl;
    }
    mpFullScreenPass = nullptr;
    mpDisplayNDFPass = nullptr;
    mFrameIndex = 0;
    mDisplayNDF = false;
    mInspectNode = false;
    mSelectedHit = false;
    mSelection = {};
    mSelectedVoxel = nullptr;
    if (mpInspector) mpInspector->reset();
}

void RayMarchingPass::execute(RenderContext* pRenderContext, const RenderData& renderData)
{
    ref<Texture> pOutputColor = renderData.getTexture(kOutputColor);
    pRenderContext->clearRtv(pOutputColor->getRTV().get(), float4(0));
    if (!mpScene)
        return;

    auto& dict = renderData.getDictionary();
    if (mOptionsChanged)
    {
        auto flags = dict.getValue(kRenderPassRefreshFlags, RenderPassRefreshFlags::None);
        dict[Falcor::kRenderPassRefreshFlags] = flags | Falcor::RenderPassRefreshFlags::RenderOptionsChanged;
        mOptionsChanged = false;
    }

    // ---- Step 1: Consume one explicit load request. Failures wait for Read. ----
    if (mLoadRequested)
    {
        mLoadRequested = false;
        try
        {
            loadSelection(pRenderContext);
        }
        catch (const std::exception& error)
        {
            mExtensionStatus = error.what();
            std::cerr << "Voxel loading failed: " << mExtensionStatus << std::endl;
        }
    }

    if (mGBuffers.empty() || !mOctreeBuffer) return;

    // Only the D switch changes geometry. Distance edits use the existing AS.
    if (mpOcean && mpOcean->stitched != mWaterD)
    {
        try
        {
            mpOcean = std::make_unique<OceanMesh>(mpDevice, pRenderContext, mpOcean->directory, mpOcean->coastSurfaces, mWaterD);
        }
        catch (const std::exception& error)
        {
            mWaterD = mpOcean->stitched;
            mExtensionStatus = error.what();
            logError("Could not switch ocean geometry: {}", mExtensionStatus);
        }
    }

    if (mDebug && mInspectNode && mSelection.valid && mpInspector)
    {
        const auto split = std::upper_bound(mGBufferSplits.begin(), mGBufferSplits.end(), mSelection.gbIndex);
        if (split != mGBufferSplits.end())
        {
            const size_t buffer = size_t(split - mGBufferSplits.begin());
            VoxelInspector::Resources resources;
            resources.material = mGBuffers[buffer];
            resources.lobes = mLobeBuffers[buffer];
            resources.primitive = mPBuffers[buffer];
            resources.localIndex = mSelection.gbIndex - (buffer ? mGBufferSplits[buffer - 1] : 0);
            resources.masksAvailable = mVisibilityMasksAvailable;
            resources.visibilityMode = mInternalVisibilityMode;
            resources.checkEllipsoid = mCheckEllipsoid;
            resources.checkCoverage = mCheckCoverage;
            resources.checkVisibility = mCheckVisibility;
            resources.coverageBlend = mCoverageBlend;
            resources.transmittanceThreshold = mTransmittanceThreshold100 / 100.f;
            resources.masks = mVisibilityMaskBuffers[buffer];
            resources.projectedAreas = mProjectedAreaBuffers[buffer];
            mpInspector->execute(pRenderContext, mpScene, pOutputColor, gridData.gridMin, gridData.voxelSize, resources);
        }
        return; // Locked selection: no picking or per-frame CPU readback is needed.
    }

    // ---- Step 2: Ray marching ----
    FALCOR_PROFILE(pRenderContext, "RayMarching");
    ref<Camera> pCamera = mpScene->getCamera();
    // A camera switch or viewport resize can restore the window's aspect ratio.
    if (mSelectedResolution == kWideResolution)
    {
        const float aspect = float(mOutputResolution.x) / float(mOutputResolution.y);
        if (pCamera->getAspectRatio() != aspect) pCamera->setAspectRatio(aspect);
    }
    if (!mSelectedVoxel)
    {
        mSelectedVoxel =
            mpDevice->createStructuredBuffer(sizeof(VoxelSelection), 1, ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
        pRenderContext->clearUAV(mSelectedVoxel->getUAV().get(), uint4(0));
    }

    mSelectedPixel = uint2(mSelectedUV.x * pOutputColor->getWidth(), mSelectedUV.y * pOutputColor->getHeight());

    if (!mDisplayNDF)
    {
        // Moana supplies its own water/ground TLAS. Other instance manifests
        // can opt into the opaque triangle meshes of the active Falcor scene.
        const bool canTraceMeshes = mpVoxelInstances && !mpOcean && mpScene->hasGeometryType(GeometryType::TriangleMesh);
        const bool traceMeshes = canTraceMeshes && mUseSceneMeshes;
        if (!mpFullScreenPass)
        {
            ProgramDesc desc;
            desc.addShaderLibrary(kShaderFile).psEntry("main");
            desc.setShaderModel(ShaderModel::SM6_5);
            // The mesh shader imports and instantiates StandardMaterial directly.
            if (!canTraceMeshes) desc.addTypeConformances(mpScene->getTypeConformances());
            DefineList defines = mpScene->getSceneDefines();
            defines.add(kBufferCountDefine, std::to_string(mBufferCount));
            defines.add("MAX_OCTREE_DEPTH", std::to_string(std::max(1u, mOctreeMaxDepth)));
            const bool bricks = mpVoxelInstances ? mpVoxelInstances->hasBricks : bool(mLeafBrickBuffer);
            defines.add("USE_LEAF_BRICKS", bricks ? "1" : "0");
            defines.add("USE_SCENE_MESH", traceMeshes ? "1" : "0");
            defines.add("USE_OCEAN_MESH", mpOcean ? "1" : "0");
            defines.add("USE_COAST_MESH", mpOcean && mpOcean->coastTriangleCount ? "1" : "0");
            if (mpVoxelInstances)
            {
                defines.add("VOXEL_INSTANCED_SCENE", "1");
                defines.add("VOXEL_PROTOTYPE_COUNT", std::to_string(mpVoxelInstances->prototypeCount));
                defines.add("SHARED_OCTREE_BUFFER", mpVoxelInstances->hasSharedOctree() ? "1" : "0");
            }
            defines.add("USE_TRANSMISSION_ROULETTE", useTransmissionRoulette() ? "1" : "0");
            mpFullScreenPass = FullScreenPass::create(mpDevice, desc, defines);
        }
        if (mDebug) pRenderContext->clearUAV(mSelectedVoxel->getUAV().get(), uint4(0));

        // Picking and diagnostics need geometric first hits. Roulette needs ordered null events.
        const bool stochastic = mStochasticTraversal && mpVoxelInstances && mCheckCoverage && mCheckEllipsoid &&
            !mDebug && !mOutputVoxelFootprint && mDrawMode == static_cast<uint32_t>(ABSDFDrawMode::Default) &&
            mMaxTransmission > 0 && !useTransmissionRoulette();
        mpFullScreenPass->addDefine("STOCHASTIC_TRAVERSAL", stochastic ? (mStochasticTraversalReference ? "2" : "1") : "0");
        mpFullScreenPass->addDefine("CHECK_ELLIPSOID", mCheckEllipsoid ? "1" : "0");
        mpFullScreenPass->addDefine("USE_SCENE_MESH", traceMeshes ? "1" : "0");
        mpFullScreenPass->addDefine("CHECK_VISIBILITY", mCheckVisibility ? "1" : "0");
        mpFullScreenPass->addDefine("LSV_MASK_SAMPLES", std::to_string(VisibilityMask::SampleCount));
        mpFullScreenPass->addDefine("LSV_MASK_RESOLUTION", std::to_string(VisibilityMask::Resolution));
        mpFullScreenPass->addDefine("CHECK_COVERAGE", mCheckCoverage ? "1" : "0");
        mpFullScreenPass->addDefine("DEBUG", mDebug ? "1" : "0");
        mpFullScreenPass->addDefine("MAX_BOUNCE", std::to_string(mMaxBounce));
        mpFullScreenPass->addDefine("VOXEL_LAMBERT_DIFFUSE", mLambertDiffuse ? "1" : "0");
        mpFullScreenPass->addDefine("VOXEL_COVERAGE_VIEW", mDrawMode == static_cast<uint32_t>(ABSDFDrawMode::Coverage) ? "1" : "0");

        ref<EnvMap> pEnvMap = mpScene->getEnvMap();
        mpFullScreenPass->addDefine("USE_ANALYTIC_LIGHTS", mpScene->useAnalyticLights() ? "1" : "0");
        mpFullScreenPass->addDefine("USE_ENV_MAP", pEnvMap ? "1" : "0");
        if (pEnvMap)
        {
            if (!mpEnvMapSampler || mpEnvMapSampler->getEnvMap() != pEnvMap)
                mpEnvMapSampler = std::make_unique<EnvMapSampler>(mpDevice, pEnvMap);
        }
        if (mUseEmissiveLight)
        {
            if (VoxelizationBase::LightChanged)
            {
                mpScene->getILightCollection(pRenderContext);
                mpFullScreenPass->addDefine("USE_EMISSIVE_LIGHTS", mpScene->useEmissiveLights() ? "1" : "0");
                VoxelizationBase::LightChanged = false;
                pRenderContext->submit(true);
                return;
            }
        }
        else
        {
            mpFullScreenPass->addDefine("USE_EMISSIVE_LIGHTS", "0");
        }

        auto var = mpFullScreenPass->getRootVar();
        if (traceMeshes)
            mpScene->bindShaderDataForRaytracing(pRenderContext, var["gScene"]);
        else
            mpScene->bindShaderData(var["gScene"]);
        if (pEnvMap)
            mpEnvMapSampler->bindShaderData(var["gEnvMapSampler"]);

        for (size_t i = 0; i < mGBuffers.size(); ++i)
        {
            var["gBuffer"][i] = mGBuffers[i];
            var["lobeBuffer"][i] = mLobeBuffers[i];
            var["pBuffer"][i] = mPBuffers[i];
            var["visibilityMaskBuffer"][i] = mVisibilityMaskBuffers[i];
            var["totalProjectedAreaBuffer"][i] = mProjectedAreaBuffers[i];
        }
        var["selectedVoxel"] = mSelectedVoxel;
        auto cb = var["CB"];
        if (mpVoxelInstances)
        {
            mpVoxelInstances->bind(var);
            if (mpOcean)
            {
                mpOcean->bind(var);
                if (mpOcean->coastTriangleCount)
                {
                    cb["terrainHeightBlend"] = mTerrainHeightBlend;
                    cb["terrainBlendOffset"] = mTerrainBlendOffset;
                }
                cb["oceanEnabled"] = mOceanEnabled;
                cb["oceanIor"] = mWaterD ? MoanaWater::kIor : mOceanIor;
                cb["oceanSlope"] = float3(mWaterD ? MoanaWater::kNormalScale : 1.f, MoanaWater::kMinNormalY, MoanaWater::kMinHeight);
                cb["oceanSigmaA"] = mWaterD ? float3(-std::log(MoanaWater::kRed), -std::log(MoanaWater::kGreen),
                                                    -std::log(MoanaWater::kBlue)) / mWaterDistance : float3(0.f);
            }
        }
        else
        {
            var["octreeBuffer"] = mOctreeBuffer;
            if (mLeafBrickBuffer)
            {
                var["leafBricks"] = mLeafBrickBuffer;
                cb["firstBrickNode"] = mFirstBrickNode;
            }
            auto grid = var["GridData"];
            grid["gridMin"] = gridData.gridMin;
            grid["voxelSize"] = gridData.voxelSize;
            grid["voxelCount"] = gridData.voxelCount;
            grid["octreeMaxDepth"] = mOctreeMaxDepth;
        }
        cb["pixelCount"] = mOutputResolution;
        cb["invVP"] = math::inverse(pCamera->getViewProjMatrixNoJitter());
        cb["shadowBias"] = (mShadowBias100 / 100.f) / (mpVoxelInstances ? 1.f : gridData.voxelSize.x);
        cb["drawMode"] = mDrawMode;
        cb["frameIndex"] = mFrameIndex;
        cb["minPdf"] = mMinPdf100 / 100;
        cb["transmittanceThreshold"] = mTransmittanceThreshold100 / 100;
        cb["selectedPixel"] = mSelectedPixel;
        cb["pickEnabled"] = mDebug;
        cb["renderBackGround"] = mRenderBackGround;
        cb["outputVoxelFootprint"] = mOutputVoxelFootprint;
        cb["clearColor"] = float4(mClearColor, 0);
        cb["tanHalfFovY"] = std::tan(Falcor::focalLengthToFovY(pCamera->getFocalLength(), pCamera->getFrameHeight()) * 0.5f);
        cb["forcedLOD"] = mForcedLOD;
        cb["lodSwitchThreshold"] = mLodSwitchThreshold;
        cb["maxLODLevel"] = mMaxLODLevel;
        cb["availableLODLevels"] = mAvailableLODLevels;
        cb["reflectionLodMode"] = mAvailableLODLevels > 0 ? mReflectionLodMode : 0u;
        cb["materialSpreadScale"] = mMaterialSpreadScale;
        for (size_t i = 0; i < mGBufferSplits.size(); ++i)
            cb["gbSplits"][i] = mGBufferSplits[i];
        cb["coverageBlend"] = mCoverageBlend;
        cb["internalVisibilityMode"] = mInternalVisibilityMode;
        cb["visibilityMasksAvailable"] = mVisibilityMasksAvailable;
        cb["maxTransmission"] = mMaxTransmission;
        if (useTransmissionRoulette())
        {
            cb["transmissionRouletteStart"] = mTransmissionRouletteStart;
            cb["transmissionRouletteSurvival"] = mTransmissionRouletteSurvival;
        }
        cb["maskIncidentDirection"] = mMaskIncidentDirection;
        cb["maskLobe"] = mMaskLobe;
        mFrameIndex++;

        mpFbo->attachColorTarget(pOutputColor, 0);
        mpFullScreenPass->execute(pRenderContext, mpFbo);
    }
    else
    {
        if (!mpDisplayNDFPass)
        {
            ProgramDesc desc;
            desc.addShaderLibrary(kDisplayShaderFile).psEntry("main");
            desc.setShaderModel(ShaderModel::SM6_5);
            DefineList defines;
            defines.add(kBufferCountDefine, std::to_string(mBufferCount));
            mpDisplayNDFPass = FullScreenPass::create(mpDevice, desc, defines);
        }
        auto var = mpDisplayNDFPass->getRootVar();
        for (size_t i = 0; i < mGBuffers.size(); ++i)
        {
            var["gBuffer"][i] = mGBuffers[i];
            var["lobeBuffer"][i] = mLobeBuffers[i];
        }
        var["selectedVoxel"] = mSelectedVoxel;

        auto cb = var["CB"];
        cb["clearColor"] = float4(mClearColor, 0);
        for (size_t i = 0; i < mGBufferSplits.size(); ++i)
            cb["gbSplits"][i] = mGBufferSplits[i];

        mpFbo->attachColorTarget(pOutputColor, 0);
        mpDisplayNDFPass->execute(pRenderContext, mpFbo);
    }

    // Debug is the ONLY path that copies selection to the CPU and waits for it.
    // NDF rendering consumes the GPU buffer directly and preserves its selection.
    if (mDebug && !mDisplayNDF && mSelectedVoxel)
    {
        if (!mpSelectedVoxelStaging)
            mpSelectedVoxelStaging = mpDevice->createBuffer(mSelectedVoxel->getSize(), ResourceBindFlags::None, MemoryType::ReadBack);
        pRenderContext->copyResource(mpSelectedVoxelStaging.get(), mSelectedVoxel.get());
        pRenderContext->submit(true);
        mSelection = *static_cast<const VoxelSelection*>(mpSelectedVoxelStaging->map());
        mpSelectedVoxelStaging->unmap();

        if (mSelection.valid)
        {
            mSelectedHit = true;
            mSelectedGbOffset = mSelection.gbIndex;
            mSelectedCellInt = mSelection.nodeMinCell;
        }
        else
        {
            mSelectedHit = false;
            mSelectedGbOffset = 0xFFFFFFFF;
            mSelectedCellInt = int3(-1);
        }
    }
}

void RayMarchingPass::compile(RenderContext* pRenderContext, const CompileData& compileData)
{
    mUseEmissiveLight = false;
    VoxelizationBase::LightChanged = true;
}

void RayMarchingPass::renderUI(Gui::Widgets& widget)
{
    // ---- File selection (from ReadVoxelPass) ----
    const bool refreshFiles = widget.button("Refresh files");
    if (!mFileListInitialized || VoxelizationBase::FileUpdated || refreshFiles)
    {
        const auto previousFile = selectedFile < filePaths.size() ? filePaths[selectedFile] : std::filesystem::path{};
        filePaths.clear();
        selectedFile = 0;
        mFileListError.clear();
        // A missing/inaccessible directory must not unwind out of the UI callback.
        std::error_code ec;
        for (std::filesystem::directory_iterator it(VoxelizationBase::ResourceFolder, ec), end;
             !ec && it != end; it.increment(ec))
        {
            // Metadata is a sidecar (<file>.bin.meta), not a selectable voxel
            // data file. Keep the dropdown restricted to binary voxel files.
            if (it->is_regular_file(ec) && it->path().extension() == ".bin")
            {
                filePaths.push_back(it->path());
            }
            if (ec) break;
        }
        if (ec)
        {
            mFileListError = "Cannot list voxel files in " + VoxelizationBase::ResourceFolder + ": " + ec.message();
            logWarning("RayMarchingPass: {}", mFileListError);
        }
        // Preserve a script-specified file outside ResourceFolder as well.
        if (!previousFile.empty())
        {
            auto previous = std::find(filePaths.begin(), filePaths.end(), previousFile);
            if (previous == filePaths.end()) { filePaths.push_back(previousFile); previous = filePaths.end() - 1; }
            selectedFile = uint32_t(previous - filePaths.begin());
        }
        mFileListInitialized = true;
        VoxelizationBase::FileUpdated = false;
    }
    if (!mFileListError.empty()) widget.text(mFileListError);
    Gui::DropdownList list;
    for (uint i = 0; i < filePaths.size(); i++)
    {
        list.push_back({i, filePaths[i].filename().string()});
    }
    if (list.empty())
        widget.text("No voxel .bin files found in " + VoxelizationBase::ResourceFolder);
    else
        widget.dropdown("File", list, selectedFile);
    widget.checkbox("Transmission leaf bricks (apply with Read)", mUseTransmissionBricks);

    bool load = mpScene && selectedFile < filePaths.size() && widget.button("Read");
    if (widget.button("Open voxel scene or grid..."))
    {
        std::filesystem::path path;
        if (openFileDialog({{"json", "Voxel instance scene"}, {"bin", "Single voxel grid"}}, path))
        {
            auto match = std::find(filePaths.begin(), filePaths.end(), path);
            if (match == filePaths.end()) { filePaths.push_back(path); match = filePaths.end() - 1; }
            selectedFile = uint32_t(match - filePaths.begin());
            load = true;
        }
    }
    if (load)
    {
        mLoadRequested = true;
        mOptionsChanged = true;
    }
    if (mGBuffers.empty()) widget.text("Select a voxel file and press Read to load it.");

    if (mpVoxelInstances)
    {
        widget.text(fmt::format("Instance scene: {} prototypes, {} placements", mpVoxelInstances->prototypeCount, mpVoxelInstances->instanceCount));
        widget.text(fmt::format("Octree max depth: {} ({} buffers)", mOctreeMaxDepth, mpVoxelInstances->octrees.size()));
    }
    else
    {
        widget.text("Voxel Size: " + ToString(gridData.voxelSize));
        widget.text("Voxel Count: " + ToString((int3)gridData.voxelCount));
        widget.text("Grid Min: " + ToString(gridData.gridMin));
        if (!mOctreeNodeCounts.empty())
        {
            widget.text("Occupied Leaf Count: " + std::to_string(mOctreeNodeCounts.back()));
            widget.text("Leaf Occupancy: " + std::to_string(mOctreeNodeCounts.back() / (float)gridData.totalVoxelCount()));
            widget.text("Resident Payload Count: " + std::to_string(mGBufferSplits.back()));
        }
        widget.text("Ray-Marching Buffer Count: " + std::to_string(mBufferCount));
    }
    if (!mExtensionStatus.empty()) widget.text(mExtensionStatus);
    mOptionsChanged |= widget.checkbox("Lambert diffuse (voxels)", mLambertDiffuse);
    if (mpVoxelInstances && !mpOcean && mpScene && mpScene->hasGeometryType(GeometryType::TriangleMesh))
    {
        mOptionsChanged |= widget.checkbox("Scene triangle meshes", mUseSceneMeshes);
        widget.tooltip("Trace opaque scene meshes with the voxel instances in Default mode, including shadows.");
    }
    if (mpOcean && mpOcean->coastTriangleCount)
    {
        widget.text(fmt::format("Coast mesh: {} triangles (Lambert)", mpOcean->coastTriangleCount));
        mOptionsChanged |= widget.checkbox("Terrain height blend", mTerrainHeightBlend);
        widget.tooltip("Blend textured terrain from its base albedo at low elevations to the full texture uphill.");
        if (mTerrainHeightBlend)
        {
            mOptionsChanged |= widget.var("Terrain blend offset", mTerrainBlendOffset, -10000.f, 30000.f, 10.f);
            widget.tooltip("Shift both elevations in world Y units. Zero restores the original 100 to 1000 range.");
            widget.text(fmt::format("Blend range: Y = {:.0f} to {:.0f}", 100.f + mTerrainBlendOffset, 1000.f + mTerrainBlendOffset));
        }
    }
    if (mpOcean)
    {
        mOptionsChanged |= widget.checkbox("Ocean mesh", mOceanEnabled);
        widget.tooltip("Trace the triangle ocean in Default draw mode. Disable to inspect the submerged voxels.");
        widget.text(fmt::format("Ocean: {} triangles", mpOcean->triangleCount));
        mOptionsChanged |= widget.checkbox("Water D", mWaterD);
        widget.tooltip("Moana dielectric, enhanced wave normals and RGB absorption. Disable to use the manifest IOR.");
        if (mWaterD)
        {
            widget.text(fmt::format("Ocean IOR: {:.3f}, wave slope: {:.1f}x", MoanaWater::kIor, MoanaWater::kNormalScale));
            mOptionsChanged |= widget.var("Water reference distance", mWaterDistance, 0.01f, 1.e6f, 1.f);
            widget.tooltip("World distance at which RGB transmittance reaches (0.45, 0.80, 0.90). Larger distances give clearer water.");
        }
        else
            mOptionsChanged |= widget.var("Ocean IOR", mOceanIor, 1.0001f, 3.f, 0.001f);
    }
    if (!mGBuffers.empty())
    {
        if (mAvailableLODLevels > 0)
        {
            mOptionsChanged |= widget.slider("LOD switch threshold", mLodSwitchThreshold, 1.f, 2.f);
            widget.tooltip("Switch to the parent when one pixel exceeds this many child voxel widths. "
                           "1.414 selects the nearest level in log space. 1 restores the previous rule.");
        }
        Gui::DropdownList modes = {{1, "Bitmask"}, {2, "Off"}};
        if (mProjectedAreasAvailable) modes.push_back({3, "Projected area ratio"});
        if (widget.dropdown("Internal visibility", modes, mInternalVisibilityMode)) mOptionsChanged = true;
        if (mpVoxelInstances)
        {
            mOptionsChanged |= widget.checkbox("Stochastic octree traversal", mStochasticTraversal);
            widget.tooltip("Test coverage inside each instance octree. Requires default shading, coverage, ellipsoids, "
                           "a positive transmission limit, and no picking, footprint output or transmission roulette.");
            if (mStochasticTraversal)
            {
                mOptionsChanged |= widget.checkbox("Ordered reference (same samples)", mStochasticTraversalReference);
                widget.tooltip("Validate the fast traversal by processing the same random decisions in distance order.");
            }
        }
        std::string maxTransmissionText = std::to_string(mMaxTransmission);
        if (widget.textbox("Max null transmissions", maxTransmissionText))
        {
            uint32_t value = 0;
            const char* end = maxTransmissionText.data() + maxTransmissionText.size();
            const auto [ptr, error] = std::from_chars(maxTransmissionText.data(), end, value);
            if (error == std::errc{} && ptr == end && value <= 1024u && value != mMaxTransmission)
            {
                mMaxTransmission = value;
                mOptionsChanged = true;
            }
        }
        widget.tooltip("Enter an integer from 0 to 1024 and press Enter to apply.");
        const bool rouletteWasActive = useTransmissionRoulette();
        mOptionsChanged |= widget.checkbox("Russian roulette for straight-through rays", mTransmissionRoulette);
        if (mTransmissionRoulette)
        {
            mOptionsChanged |= widget.var("First consecutive transmission for roulette", mTransmissionRouletteStart, 1u, 1024u);
            mOptionsChanged |= widget.var("Transmission survival probability", mTransmissionRouletteSurvival, 0.01f, 1.f);
        }
        if (rouletteWasActive != useTransmissionRoulette()) mpFullScreenPass = nullptr;
        if (widget.var("Mask incident direction", mMaskIncidentDirection)) mOptionsChanged = true;
        if (widget.slider("Mask lobe", mMaskLobe, 0u, 7u)) mOptionsChanged = true;
    }
    if (!mpVoxelInstances)
    {
        widget.text("Max Polygon Count: " + std::to_string(gridData.maxPolygonCount));
        widget.text("Total Polygon Count: " + std::to_string(gridData.totalPolygonCount));

        if (mOctreeMaxDepth > 0)
        {
            widget.text("Octree Max Depth: " + std::to_string(mOctreeMaxDepth));
            widget.text("Available LOD Levels: " + std::to_string(mAvailableLODLevels));
            if (mHasVoxelMetadata)
            {
                widget.text("Voxel Format Version: " + std::to_string(mVoxelFormatVersion));
                widget.text("Voxel Producer: " + mVoxelProducer);
                widget.text("LOD Build Mode: " + mVoxelLodMode);
            }
            uint32_t totalNodes = 0;
            for (auto c : mOctreeNodeCounts)
                totalNodes += c;
            widget.text("Octree Total Nodes: " + std::to_string(totalNodes));
        }
    }

    // ---- Ray marching controls (original) ----
    if (widget.checkbox("Debug", mDebug))
    {
        mOptionsChanged = true;
        if (!mDebug) { mInspectNode = false; mDisplayNDF = false; }
    }
    if (mDebug)
    {
        if (mSelectedHit)
        {
            if (mpVoxelInstances)
                widget.text(fmt::format("Selected instance {}, prototype {}", mSelection.reserved, mSelection.reserved2));
            widget.text("Selected node min cell: " + ToString(mSelectedCellInt));
            widget.text("Selected node size: " + std::to_string(mSelection.nodeSize) + " leaf cells");
            widget.text("Selected node data index: " + std::to_string(mSelectedGbOffset));
            if (!mpVoxelInstances && widget.checkbox("Inspect isolated node", mInspectNode))
            {
                mOptionsChanged = true;
                if (mInspectNode)
                {
                    mDisplayNDF = false;
                    if (!mpInspector) mpInspector = std::make_unique<VoxelInspector>(mpDevice);
                    mpInspector->select(mSelection);
                }
            }
        }
        else widget.text("Click a voxel to select a node for inspection.");
        if (mInspectNode && mpInspector)
        {
            mOptionsChanged |= mpInspector->renderUI(widget);
            return;
        }
        int maxLOD = (int)std::min(mOctreeMaxDepth, mAvailableLODLevels);
        mForcedLOD = std::min(mForcedLOD, maxLOD);
        mMaxLODLevel = std::min(mMaxLODLevel, maxLOD);
        if (widget.slider("Forced LOD", mForcedLOD, -1, maxLOD))
            mOptionsChanged = true;
        if (mForcedLOD >= 0)
            widget.text("LOD " + std::to_string(mForcedLOD) + ": node size = " +
                        std::to_string(1u << mForcedLOD) + " leaf cells per side");

        // Max LOD level cap for dynamic LOD
        if (widget.slider("Max LOD Level", mMaxLODLevel, -1, maxLOD))
            mOptionsChanged = true;
        if (mMaxLODLevel >= 0)
            widget.text("LOD cap at level " + std::to_string(mMaxLODLevel)
                        + ": node size = " + std::to_string(1u << mMaxLODLevel) + " leaf cells per side");
    }
    if (widget.checkbox("Use Emissive Light", mUseEmissiveLight))
        mOptionsChanged = true;
    if (widget.checkbox("Check Ellipsoid", mCheckEllipsoid))
        mOptionsChanged = true;
    if (widget.checkbox("Check Visibility", mCheckVisibility))
        mOptionsChanged = true;
    if (widget.checkbox("Check Coverage", mCheckCoverage))
        mOptionsChanged = true;
    if (mCheckCoverage)
    {
        if (widget.slider("Coverage Blend", mCoverageBlend, 0.0f, 1.0f))
            mOptionsChanged = true;
    }
    if (widget.slider("Shadow Bias(x100)", mShadowBias100, 0.0f, 0.2f))
        mOptionsChanged = true;
    if (widget.slider("Min Pdf(x100)", mMinPdf100, 0.0f, 0.2f))
        mOptionsChanged = true;
    if (widget.slider("T Threshold(x100)", mTransmittanceThreshold100, 0.0f, 10.0f))
        mOptionsChanged = true;
    if (widget.dropdown("Draw Mode", reinterpret_cast<ABSDFDrawMode&>(mDrawMode)))
        mOptionsChanged = true;
    if (widget.slider("Max Bounce", mMaxBounce, 0u, 10u))
        mOptionsChanged = true;
    static const Gui::DropdownList reflectionLodModes = {{0, "Inherit hit LOD"}, {kMaterialRayCone, "Material ray cone"}};
    mOptionsChanged |= widget.dropdown("Reflection LOD", reflectionLodModes, mReflectionLodMode);
    if (mReflectionLodMode == kMaterialRayCone)
    {
        std::string spreadText = fmt::format("{}", mMaterialSpreadScale);
        if (widget.textbox("Material spread scale", spreadText))
        {
            float value;
            const char* end = spreadText.data() + spreadText.size();
            const auto [ptr, error] = std::from_chars(spreadText.data(), end, value);
            if (error == std::errc{} && ptr == end && std::isfinite(value) && value >= 0.f && value != mMaterialSpreadScale)
            {
                mMaterialSpreadScale = value;
                mOptionsChanged = true;
            }
        }
        widget.tooltip("Scales the angle added by each surface reflection. 0 keeps the incoming angle. Press Enter to apply.");
    }
    if (mDebug && widget.checkbox(mpVoxelInstances ? "Display NDF (prototype space)" : "Display NDF", mDisplayNDF))
        mOptionsChanged = true;
    if (widget.checkbox("Show environment background", mRenderBackGround))
        mOptionsChanged = true;
    widget.tooltip("Show the environment map to the camera, including through gaps. The environment still lights surfaces when this is off.");
    if (widget.rgbColor("Background color", mClearColor))
        mOptionsChanged = true;
    widget.tooltip("Linear RGB used when the environment background is hidden or no environment map is active.");

    {
        Gui::DropdownList list_res;
        for (uint32_t resolution : kResolutionPresets)
        {
            list_res.push_back({resolution, resolution == kWideResolution ? "1280 x 540" : std::to_string(resolution)});
        }
        if (widget.dropdown("Output Resolution", list_res, mSelectedResolution))
        {
            mOutputResolution = outputSizeForPreset(mSelectedResolution);
            ref<Camera> camera = mpScene ? mpScene->getCamera() : nullptr;
            if (camera)
                camera->setAspectRatio(mOutputResolution.x / (float)mOutputResolution.y);
            requestRecompile();
        }
    }

    if (mDebug) widget.text("Selected Pixel: " + ToString(mSelectedPixel));
}

void RayMarchingPass::setScene(RenderContext* pRenderContext, const ref<Scene>& pScene)
{
    mpScene = pScene;
    if (mSelectedResolution != 0 && mpScene && mpScene->getCamera())
        mpScene->getCamera()->setAspectRatio(float(mOutputResolution.x) / float(mOutputResolution.y));
    mpFullScreenPass = nullptr;
    mpDisplayNDFPass = nullptr;
    mInspectNode = false;
    mSelectedHit = false;
    mSelection = {};
    mSelectedVoxel = nullptr;
    mpSelectedVoxelStaging = nullptr;
    if (mpInspector) mpInspector->reset();
    mUseEmissiveLight = false;
}

bool RayMarchingPass::onMouseEvent(const MouseEvent& mouseEvent)
{
    if (mDebug && mInspectNode && mpInspector)
    {
        const bool handled = mpInspector->onMouseEvent(mouseEvent);
        mOptionsChanged |= handled;
        return handled;
    }
    if (mDebug && !mDisplayNDF && mouseEvent.type == MouseEvent::Type::ButtonDown && mouseEvent.button == Input::MouseButton::Left)
    {
        mSelectedUV = mouseEvent.pos;
        return true;
    }
    return false;
}

void RayMarchingPass::readFileRange(std::ifstream& f, size_t& offset, size_t bytes, void* dst, size_t fileSize)
{
    FALCOR_CHECK(offset <= fileSize && bytes <= fileSize - offset, "Truncated voxel file.");
    f.seekg(offset, std::ios::beg);
    FALCOR_CHECK(f.read(reinterpret_cast<char*>(dst), bytes), "Cannot read voxel file.");
    offset += bytes;
}
