#include "MeshClipmap.h"
#include "GPISOctree.h"
#include "MeshDistanceField.h"
#include "Utils/NumericRange.h"
#include <slang-gfx.h>
#include <algorithm>
#include <cmath>
#include <execution>

using namespace Falcor;

MeshClipmap::~MeshClipmap() = default;

namespace
{
int wrap(int index, int resolution)
{
    const int remainder = index % resolution;
    return remainder < 0 ? remainder + resolution : remainder;
}

void validateSize(ref<Device> device, uint32_t resolution, uint32_t levelCount)
{
    FALCOR_CHECK(resolution >= 9 && resolution <= 129 && ((resolution - 1) & (resolution - 2)) == 0,
                 "LatticeGPIS: clipmap resolution must be 9, 17, 33, 65 or 129 nodes.");
    FALCOR_CHECK(levelCount >= 1 && levelCount <= 12, "LatticeGPIS: clipmap level count must be in [1,12].");
    FALCOR_CHECK(resolution * levelCount <= device->getGfxDevice()->getDeviceInfo().limits.maxTextureDimension3D,
                 "LatticeGPIS: the clipmap atlas exceeds this device's maximum 3D texture dimension.");
}
}

MeshClipmap::MeshClipmap(ref<Device> device, const std::filesystem::path& path, uint32_t resolution, uint32_t levelCount, float padding)
    : MeshClipmap(device, std::make_shared<MeshDistanceField>(path), resolution, levelCount, padding)
{}

MeshClipmap::MeshClipmap(ref<Device> device, std::shared_ptr<const MeshDistanceField> mesh, uint32_t resolution,
                         uint32_t levelCount, float padding)
    : mpMesh(std::move(mesh)), mResolution(int(resolution))
{
    FALCOR_CHECK(mpMesh, "LatticeGPIS: a mesh is required for the SDF clipmap.");
    validateSize(device, resolution, levelCount);
    FALCOR_CHECK(std::isfinite(padding) && padding >= 0.f, "LatticeGPIS: clipmap padding must be finite and nonnegative.");
    initializeWorldGrid(device, levelCount, getMeshBounds(), padding);
}

MeshClipmap::MeshClipmap(ref<Device> device, uint32_t resolution, uint32_t levelCount, const AABB& worldBounds, FieldRowSampler sampler)
    : mSampleFieldRow(std::move(sampler)), mResolution(int(resolution))
{
    validateSize(device, resolution, levelCount);
    FALCOR_CHECK(mSampleFieldRow && worldBounds.valid(), "Invalid world-space field clipmap layout.");
    initializeWorldGrid(device, levelCount, worldBounds, 0.f);
}

void MeshClipmap::initializeWorldGrid(ref<Device> device, uint32_t levelCount, const AABB& bounds, float padding)
{
    const float3 extent = bounds.extent();
    const double side = double(std::max({extent.x, extent.y, extent.z})) + 2.0 * padding;
    const int cells = mResolution - 1;
    // Each child stays one parent cell inside its parent. Three coarse cells of padding
    // leave all mesh faces reachable by the finest grid, even through all nested insets.
    const float coarseSpacing = float(side / double(cells - 6));
    FALCOR_CHECK(coarseSpacing > 0.f && std::isfinite(coarseSpacing), "LatticeGPIS: mesh clipmap extent is not representable.");
    for (int axis = 0; axis < 3; ++axis)
    {
        const double center = (double(bounds.maxPoint[axis]) + bounds.minPoint[axis]) * 0.5;
        mBounds.minPoint[axis] = float(center - double(cells) * coarseSpacing * 0.5);
        mBounds.maxPoint[axis] = mBounds.minPoint[axis] + cells * coarseSpacing;
    }
    initialize(device, levelCount, coarseSpacing);
}

MeshClipmap::MeshClipmap(ref<Device> device, uint32_t resolution, uint32_t levelCount, float coarseSpacing, RowSampler sampler)
    : mSampleRow(std::move(sampler)), mResolution(int(resolution))
{
    validateSize(device, resolution, levelCount);
    FALCOR_CHECK(mSampleRow && coarseSpacing > 0.f && std::isfinite(coarseSpacing), "Invalid scalar clipmap layout.");
    mBounds = AABB(float3(0.f), float3((resolution - 1) * coarseSpacing));
    initialize(device, levelCount, coarseSpacing);
}

void MeshClipmap::initialize(ref<Device> device, uint32_t levelCount, float coarseSpacing)
{
    if (mSampleFieldRow)
    {
        mpOctree = std::make_unique<GPISOctree>(mResolution, int(levelCount));
        mOctreeOrigins.resize(levelCount);
    }
    mLevels.resize(levelCount);
    mFirstLevel = levelCount;
    for (uint32_t i = 0; i < levelCount; ++i)
        mLevels[i].spacing = std::ldexp(coarseSpacing, int(i) - int(levelCount - 1));
    const float3 maxPerAxis = max(abs(mBounds.minPoint), abs(mBounds.maxPoint));
    const float maxCoord = std::max({maxPerAxis.x, maxPerAxis.y, maxPerAxis.z});
    FALCOR_CHECK(std::isfinite(maxCoord) && std::nextafter(maxCoord, INFINITY) - maxCoord <= getFinestSpacing(),
                 "LatticeGPIS: the finest spacing is below world-coordinate precision. Recenter the model or reduce its clipmap levels.");
    const auto format = mSampleFieldRow ? ResourceFormat::RGBA32Float : ResourceFormat::R32Float;
    mpAtlas = device->createTexture3D(mResolution, mResolution, mResolution * levelCount, format, 1, nullptr,
                                      ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    DefineList defines;
    if (mSampleFieldRow) defines.add("PACKED_FIELD", "1");
    mpUploadPass = ComputePass::create(device, "RenderPasses/LatticeGPIS/UploadMeshClipmap.cs.slang", "main", defines);
}

AABB MeshClipmap::getMeshBounds() const
{
    return mpMesh->getBounds();
}

MeshClipmap::MeshClipmap(ref<Device> device, const MeshClipmap& spatialField)
    : mSampleFieldRow(spatialField.mSampleFieldRow), mBounds(spatialField.mBounds), mResolution(9)
{
    const int stride = (spatialField.mResolution - 1) / (mResolution - 1);
    initialize(device, 1, spatialField.mLevels.back().spacing * stride);
}

float MeshClipmap::getFinestActiveSpacing() const
{
    if (getActiveLevelCount()) return mLevels[mFirstLevel].spacing;
    return mpPreview ? mpPreview->getFinestSpacing() : mLevels.back().spacing;
}

uint32_t MeshClipmap::getOctreeNodeCount() const
{
    if (mpPreview) return mpPreview->getOctreeNodeCount();
    return mpOctree ? uint32_t(mpOctree->nodes().size()) : 0u;
}

bool MeshClipmap::FrameBudget::exhausted() const
{
    using Milliseconds = std::chrono::duration<double, std::milli>;
    return milliseconds > 0.0 && Milliseconds(std::chrono::steady_clock::now() - start).count() >= milliseconds;
}

bool MeshClipmap::childOrigin(const Level& parent, float3 cameraPosition, int3& origin) const
{
    const int childWidthInParent = (mResolution - 1) / 2;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double camera = (double(cameraPosition[axis]) - mBounds.minPoint[axis]) / parent.spacing;
        const int lower = parent.origin[axis] + 1;
        const int upper = parent.origin[axis] + childWidthInParent - 1;
        const int start = int(std::clamp(std::round(camera - childWidthInParent * 0.5), double(lower), double(upper)));
        if (camera < start - 1.0 || camera > start + childWidthInParent + 1.0) return false;
        origin[axis] = 2 * start;
    }
    return true;
}

bool MeshClipmap::update(RenderContext* context, float3 cameraPosition, double budgetMs, float fieldBandSigma)
{
    FALCOR_CHECK(all(isfinite(cameraPosition)) && std::isfinite(budgetMs) && budgetMs >= 0.0,
                 "LatticeGPIS: expected a finite camera position and a finite nonnegative clipmap update budget.");
    FrameBudget budget{std::chrono::steady_clock::now(), budgetMs};
    mUpdatedVoxels = 0;
    const int coarsest = int(mLevels.size()) - 1;
    if (budgetMs > 0.0 && !mLevels.back().valid && !mpPreview && mSampleFieldRow && mResolution > 9)
    {
        // A 9^3 preview covers precisely the root bounds while the full root is being sampled.
        std::unique_ptr<MeshClipmap> preview(new MeshClipmap(context->getDevice(), *this));
        preview->update(context, cameraPosition, 0.0, fieldBandSigma);
        mUpdatedVoxels = preview->getUpdatedVoxelCount();
        mpPreview = std::move(preview);
        return true;
    }

    const uint32_t previousFirst = mFirstLevel;
    mFirstLevel = uint32_t(mLevels.size());
    bool published = false;
    for (int i = coarsest; i >= 0; --i)
    {
        int3 origin(0);
        if (i < coarsest && !childOrigin(mLevels[i + 1], cameraPosition, origin)) break;
        Level& level = mLevels[i];
        if (!level.valid || any(level.origin != origin))
        {
            // Always advance at least one batch in a working frame, even with a tiny budget.
            if (mUpdatedVoxels && budget.exhausted()) break;
            const bool obsolete = any(level.origin != origin) &&
                (budgetMs == 0.0 || any(abs(level.origin - origin) >= int3(mResolution)));
            if (level.dirtyRegions.empty() || obsolete) beginUpdate(level, origin);
            // The minimum-size root itself serves as the initial preview.
            const bool needsInitialRoot = i == coarsest && !mpPreview;
            advanceUpdate(context, i, needsInitialRoot ? FrameBudget{budget.start, 0.0} : budget);
            if (!level.valid) break;
            if (i < coarsest && any(level.origin != origin))
            {
                // The camera moved during the fill. A completed window is still a valid
                // world-space refinement as long as its transition faces are inside its parent.
                const int3 parentOrigin = mLevels[i + 1].origin;
                const int3 lower = 2 * (parentOrigin + 1);
                const int3 upper = 2 * (parentOrigin + (mResolution - 1) / 2 - 1);
                if (any(level.origin < lower) || any(level.origin > upper)) break;
            }
            published = true;
        }
        mFirstLevel = uint32_t(i);
    }
    if (mLevels.back().valid) mpPreview.reset();
    if (mpPreview) mpPreview->publishOctree(context, fieldBandSigma);
    else if (mpOctree) publishOctree(context, fieldBandSigma);
    return published || previousFirst != mFirstLevel;
}

void MeshClipmap::publishOctree(RenderContext* context, float fieldBandSigma)
{
    for (size_t i = mFirstLevel; i < mLevels.size(); ++i) mOctreeOrigins[i] = mLevels[i].origin;
    mOctreeUploadPending |= mpOctree->update(mOctreeOrigins, int(mFirstLevel), fieldBandSigma);
    if (!mOctreeUploadPending) return;
    const auto& nodes = mpOctree->nodes();
    FALCOR_CHECK(nodes.size() + 3 <= (std::numeric_limits<uint32_t>::max() >> 5), "GPIS octree exceeds packed entry range.");
    if (!mpOctreeNodes || mpOctreeNodes->getElementCount() < nodes.size())
        mpOctreeNodes = context->getDevice()->createStructuredBuffer(sizeof(uint32_t), uint32_t(nodes.size()),
                                                                     ResourceBindFlags::ShaderResource);
    context->updateBuffer(mpOctreeNodes.get(), nodes.data(), 0, nodes.size() * sizeof(uint32_t));
    if (fieldBandSigma > 0.f)
    {
        // Each entry points into this same world tree, or directly to an enclosing
        // uniform leaf. A ray can start its lookup close to the active cell size.
        const uint32_t dim = uint32_t(mResolution - 1) / 4 + 1;
        const uint32_t levels = uint32_t(mLevels.size());
        if (!mpOctreeEntries)
            mpOctreeEntries = context->getDevice()->createStructuredBuffer(sizeof(uint32_t), dim * dim * dim * levels,
                ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
        if (!mpBuildOctreeEntries)
            mpBuildOctreeEntries = ComputePass::create(context->getDevice(), "RenderPasses/LatticeGPIS/BuildOctreeEntries.cs.slang", "main");
        auto vars = mpBuildOctreeEntries->getRootVar();
        vars["gNodes"] = mpOctreeNodes;
        vars["gEntries"] = mpOctreeEntries;
        vars["gResolution"] = uint32_t(mResolution);
        vars["gLevelCount"] = levels;
        vars["gFirstLevel"] = mFirstLevel;
        for (size_t i = mFirstLevel; i < levels; ++i) vars["gOrigins"][i] = int4(mOctreeOrigins[i], 0);
        mpBuildOctreeEntries->execute(context, uint3(dim, dim, dim * (levels - mFirstLevel)));
    }
    mOctreeUploadPending = false;
}

void MeshClipmap::beginUpdate(Level& level, int3 origin)
{
    level.boundsDirty = true;
    const int3 delta = origin - level.origin;
    const bool refill = !level.valid || any(abs(delta) >= int3(mResolution));
    level.dirtyRegions.clear();
    level.regionIndex = 0;
    level.nextRow = 0;
    level.valid = false;
    level.origin = origin;
    if (refill)
    {
        level.ringOffset = int3(0);
        level.dirtyRegions.push_back({int3(0), int3(mResolution)});
    }
    else
    {
        for (int axis = 0; axis < 3; ++axis)
            level.ringOffset[axis] = wrap(level.ringOffset[axis] + delta[axis], mResolution);

        // Remove each axis' newly exposed slab from the remaining box so edges
        // and corners shared by two or three slabs are sampled exactly once.
        int3 lower(0), upper(mResolution);
        for (int axis = 0; axis < 3; ++axis)
        {
            if (delta[axis] > 0)
            {
                int3 slabStart = lower;
                slabStart[axis] = mResolution - delta[axis];
                level.dirtyRegions.push_back({slabStart, upper});
                upper[axis] = slabStart[axis];
            }
            if (delta[axis] < 0)
            {
                int3 slabEnd = upper;
                slabEnd[axis] = -delta[axis];
                level.dirtyRegions.push_back({lower, slabEnd});
                lower[axis] = slabEnd[axis];
            }
        }
    }
}

void MeshClipmap::advanceUpdate(RenderContext* context, int index, const FrameBudget& budget)
{
    Level& level = mLevels[index];
    size_t regionIndex = level.regionIndex;
    int row = level.nextRow;
    mDistances.clear();
    mFieldValues.clear();
    mRows.clear();
    do
    {
        const Region& region = level.dirtyRegions[regionIndex];
        const int3 size = region.upper - region.lower;
        const int totalRows = size.y * size.z;
        const int remaining = totalRows - row;
        // Both long SDF rows and many short rows have a cost. Check the clock between small parallel batches.
        const int batch = budget.milliseconds > 0.0 ? std::min(remaining, std::min(32, 1024 / size.x)) : remaining;
        sampleRows(index, region, row, batch);
        row += batch;
        if (row == totalRows)
        {
            ++regionIndex;
            row = 0;
        }
    } while (regionIndex < level.dirtyRegions.size() && !budget.exhausted());

    // Only acknowledge rows after their upload was submitted. A failed batch can be repeated.
    upload(context);
    level.regionIndex = regionIndex;
    level.nextRow = row;
    if (regionIndex == level.dirtyRegions.size())
    {
        level.valid = true;
        level.dirtyRegions.clear();
    }
}

void MeshClipmap::sampleRows(int index, const Region& region, int firstRow, int rowCount)
{
    const Level& level = mLevels[index];
    const int3 size = region.upper - region.lower;
    const size_t base = mSampleFieldRow ? mFieldValues.size() : mDistances.size();
    const size_t rowBase = mRows.size();
    const size_t newSize = base + size_t(size.x) * rowCount;
    if (mSampleFieldRow) mFieldValues.resize(newSize);
    else mDistances.resize(newSize);
    mRows.resize(rowBase + rowCount);
    NumericRange<int> rows(0, rowCount);
    std::for_each(std::execution::par, rows.begin(), rows.end(), [&](int row)
    {
        const int logicalRow = firstRow + row;
        const int3 local = region.lower + int3(0, logicalRow % size.y, logicalRow / size.y);
        const int3 node = level.origin + local;
        const float3 start(mBounds.minPoint.x, mBounds.minPoint.y + node.y * level.spacing, mBounds.minPoint.z + node.z * level.spacing);
        const uint32_t offset = uint32_t(base + size_t(row) * size.x);
        if (mSampleFieldRow) mSampleFieldRow(start, level.spacing, node.x, size.x, mFieldValues.data() + offset);
        else if (mSampleRow) mSampleRow(index, node, size.x, mDistances.data() + offset);
        else mpMesh->sampleRow(start, level.spacing, size.x, mDistances.data() + offset, node.x);
        int3 dst = (local + level.ringOffset) % int3(mResolution);
        dst.z += index * mResolution;
        mRows[rowBase + row] = uint4(dst.x + mResolution * (dst.y + mResolution * dst.z), offset, size.x, 0);
    });
    if (mpOctree)
    {
        // Include range reduction in this batch's CPU time budget. These static
        // samples only become visible when the complete level and index are published.
        for (int i = 0; i < rowCount; ++i)
        {
            const int logicalRow = firstRow + i;
            const int3 node = level.origin + region.lower + int3(0, logicalRow % size.y, logicalRow / size.y);
            mpOctree->recordRow(index, node, size.x, mFieldValues.data() + base + size_t(i) * size.x);
        }
    }
}

void MeshClipmap::upload(RenderContext* context)
{
    auto stage = [&](ref<Buffer>& buffer, const auto& data)
    {
        const uint32_t stride = sizeof(data[0]);
        if (!buffer || buffer->getElementCount() < data.size())
            buffer = context->getDevice()->createStructuredBuffer(stride, uint32_t(data.size()), ResourceBindFlags::ShaderResource);
        context->updateBuffer(buffer.get(), data.data(), 0, data.size() * stride);
    };
    if (mSampleFieldRow) stage(mpDistances, mFieldValues);
    else stage(mpDistances, mDistances);
    stage(mpRows, mRows);
    auto vars = mpUploadPass->getRootVar();
    vars["gAtlas"] = mpAtlas;
    vars["gDistances"] = mpDistances;
    vars["gRows"] = mpRows;
    vars["gResolution"] = uint32_t(mResolution);
    vars["gRowCount"] = uint32_t(mRows.size());
    const uint32_t groupsX = std::min(256u, uint32_t(mRows.size()));
    vars["gGroupsX"] = groupsX;
    mpUploadPass->execute(context, groupsX * 64, (uint32_t(mRows.size()) + groupsX - 1) / groupsX);
    mUpdatedVoxels += mSampleFieldRow ? mFieldValues.size() : mDistances.size();
}

void MeshClipmap::bindNodeBounds(RenderContext* context, const ShaderVar& root, float spacing, float radiusInEll)
{
    if (mpPreview && !getActiveLevelCount())
    {
        mpPreview->bindNodeBounds(context, root, spacing, radiusInEll);
        return;
    }

    // Each 8^3 node is the world-aligned parent of eight 4^3 entry tiles.
    // Like the entry cache, reserve one extra row for non-aligned windows.
    const uint32_t dim = uint32_t(mResolution - 1) / 8u + 1u;
    if (!mpBuildNodeBounds)
    {
        DefineList defines;
        defines.add("GPIS_CLIP_BOUNDS", "1");
        defines.add("GPIS_MESH_CLIPMAP", "1");
        defines.add("GPIS_UNIFIED_FIELD", "1");
        mpBuildNodeBounds = ComputePass::create(context->getDevice(), "RenderPasses/LatticeGPIS/BuildOctreeBounds.cs.slang",
                                               "main", defines);
    }
    if (!mpNodeBounds)
        mpNodeBounds = context->getDevice()->createStructuredBuffer(GPISOctree::kBoundsStride, dim * dim * dim * uint32_t(mLevels.size()),
                                                                    ResourceBindFlags::ShaderResource | ResourceBindFlags::UnorderedAccess);
    if (spacing != mBoundsSpacing || radiusInEll != mBoundsRadius)
    {
        for (auto& level : mLevels) level.boundsDirty = true;
        mBoundsSpacing = spacing;
        mBoundsRadius = radiusInEll;
    }
    bool bound = false;
    for (int i = int(mLevels.size()) - 1; i >= int(mFirstLevel); --i)
    {
        auto& level = mLevels[i];
        if (!level.boundsDirty) continue;
        auto vars = mpBuildNodeBounds->getRootVar();
        if (!bound)
        {
            bind(vars["gField"]);
            vars["gBounds"] = mpNodeBounds;
            vars["gSpacing"] = spacing;
            vars["gRadius"] = radiusInEll;
            bound = true;
        }
        vars["gLevel"] = i;
        vars["gVoxel"] = level.spacing;
        mpBuildNodeBounds->execute(context, uint3(dim * 256u, dim, dim));
        level.boundsDirty = false;
        // Fine transition faces use the published parent, including after
        // a move while the next finer level is still being refilled.
        if (i > 0) mLevels[i - 1].boundsDirty = true;
    }
    root["gOctreeBounds"] = mpNodeBounds;
}

void MeshClipmap::bind(const ShaderVar& var) const
{
    if (mpPreview && !getActiveLevelCount())
    {
        mpPreview->bind(var);
        return;
    }
    var["clipValues"] = mpAtlas;
    var["boundsMin"] = mBounds.minPoint;
    var["boundsMax"] = mBounds.maxPoint;
    var["clipResolution"] = mResolution;
    var["clipCount"] = int(mLevels.size());
    var["clipFirstLevel"] = int(mFirstLevel);
    const auto levels = var["clipLevels"];
    const auto offsets = var["clipOffsets"];
    for (size_t i = mFirstLevel; i < mLevels.size(); ++i)
    {
        const Level& level = mLevels[i];
        levels[i] = float4(mBounds.minPoint + float3(level.origin) * level.spacing, level.spacing);
        offsets[i] = int4(level.ringOffset, 0);
    }
    if (mpOctree)
    {
        var["octreeNodes"] = mpOctreeNodes;
        // A disabled tree consists of one unresolved root. It also supplies a
        // valid descriptor for the unused entry table when starting in reference mode.
        var["octreeEntries"] = mpOctreeEntries ? mpOctreeEntries : mpOctreeNodes;
        var["octreeNodeCount"] = getOctreeNodeCount();
        const auto origins = var["octreeClipOrigins"];
        for (size_t i = mFirstLevel; i < mLevels.size(); ++i)
            origins[i] = int4(mLevels[i].origin, 0);
    }
}
