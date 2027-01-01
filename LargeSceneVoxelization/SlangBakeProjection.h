#pragma once

#include "BakeProjection.h"
#include "BakeTiming.h"
#include "SlangProjection.h"
#include "VisibleMaterialBake.h"
#include "MaskRay.h"

#include <algorithm>
#include <mutex>
#include <numeric>
#include <vector>

class SlangBakeProjection final : public BakeProjectionBatch {
    struct Device {
        explicit Device(std::shared_ptr<SlangProjection> p) : projection(std::move(p)) {}
        std::shared_ptr<SlangProjection> projection;
        std::mutex dispatchMutex;
    };

public:
    static BakeProjectionFactory makeFactory(std::shared_ptr<SlangProjection> projection, bool withMasks) {
        auto device = std::make_shared<Device>(std::move(projection));
        const bool gpuVisible = !withMasks || device->projection->supportsVisibilityMasks();
        if (!gpuVisible)
            std::cout << "  [Slang] GPU lacks FP64, using CPU for paired visible materials and visibility masks.\n";
        return [device, gpuVisible] { return std::make_unique<SlangBakeProjection>(device, gpuVisible); };
    }

    SlangBakeProjection(std::shared_ptr<Device> device, bool gpuVisible)
        : BakeProjectionBatch(SlangProjection::polygonCapacity, gpuVisible), mDevice(std::move(device)) {}

    void add(VoxelData& voxel, int3 cell, std::span<const Polygon> polygons, const BakeVisibleNode& visible) override {
        if (mInputs.size() == SlangProjection::batchCapacity ||
            mPolygons.size() + polygons.size() > SlangProjection::polygonCapacity)
            flush();

        static_assert(OCTA_RES == 4 && OCTA_SAMPLES_PER_TEXEL == 4 && MAX_VERTEX_COUNT == 6 &&
                      PROJ_RES == 64 && PROJ_PLANE_SIZE == 2.0f);
        auto& input = mInputs.emplace_back();
        for (int row = 0; row < 3; ++row) {
            input.cell[row] = cell[row];
            input.center[row] = voxel.ellipsoid.center[row];
            for (int col = 0; col < 3; ++col)
                input.matrix[row][col] = voxel.ellipsoid.B[col][row];
        }
        mRanges.push_back({static_cast<uint32_t>(mPolygons.size()), static_cast<uint32_t>(polygons.size())});
        const float3 center = float3(cell) + float3(0.5f);
        for (const auto& polygon : polygons) {
            auto& packed = mPolygons.emplace_back();
            packed.vertexCount = polygon.count;
            for (uint32_t i = 0; i < polygon.count; ++i) {
                const auto relative = polygon.vertices[i] - center;
                for (int axis = 0; axis < 3; ++axis)
                    packed.vertices[i][axis] = relative[axis];
            }
            for (int axis = 0; axis < 3; ++axis)
                packed.normal[axis] = polygon.normal[axis];
        }
        mDestinations.push_back(&voxel);
        if (!visible.inputs.empty())
            packVisible(visible, center, cell, polygons);
    }

    void flush() override {
        if (mInputs.empty()) return;
        mPrimitiveResults.resize(mInputs.size());
        mPolygonResults.resize(mInputs.size());
        const size_t numVisible = mVisibleNodes.size();
        const bool withMasks = numVisible && mVisibleDestinations.front().mask;
        const bool withStats = withMasks && mVisibleDestinations.front().timings;
        mMaterialResults.resize(numVisible);
        mMaskResults.resize(withMasks ? numVisible : 0);
        mMaskStats.resize(withStats ? numVisible : 0);
        {
            // Workers may prepare the next batch while another uses the single GPU queue.
            std::lock_guard lock(mDevice->dispatchMutex);
            const auto start = BakeTiming::Clock::now();
            mDevice->projection->compute(mInputs, mPrimitiveResults);
            mDevice->projection->computePolygons(mRanges, mPolygons, mPolygonResults);
            if (numVisible)
                mDevice->projection->computeVisible(mVisibleNodes, mPolygons, mSurfaces, mMaterialResults, mMaskResults, mMaskStats);
            dispatchSeconds += BakeTiming::secondsSince(start);
        }
        for (size_t i = 0; i < mInputs.size(); ++i) {
            auto& voxel = *mDestinations[i];
            std::ranges::copy(mPrimitiveResults[i], voxel.primitiveProjAreaFunc.coefficients);
            std::ranges::copy(mPolygonResults[i], voxel.polygonsProjAreaFunc.coefficients);
        }
        for (size_t i = 0; i < numVisible; ++i) {
            const auto& dest = mVisibleDestinations[i];
            VisibleMaterialFile::validate(mMaterialResults[i]);
            VisibleMaterialFile::applyMirrorWidths(mMaterialResults[i], dest.mirrorWidths);
            dest.material.set(mMaterialResults[i]);
            if (withMasks) {
                VisibilityMaskFile::validate(mMaskResults[i]);
                if (mMaskResults[i].sourceLobes() != mMaterialResults[i].sourceLobes())
                    throw std::runtime_error("Slang visibility mask refers to different material lobes.");
                *dest.mask = mMaskResults[i];
            }
            if (withStats) {
                dest.timings->maskCandidates += mMaskStats[i].candidates;
                dest.timings->maskRetainedSamples += mMaskStats[i].acceptedSamples;
                dest.timings->maskActiveLobes += mMaskStats[i].activeLobes;
                dest.timings->maskInvalidLobes += mMaskStats[i].invalidLobes;
            }
        }
        visibleNodes += numVisible;
        maskNodes += mMaskResults.size();
        if (numVisible) ++visibleBatches;
        projected += mInputs.size();
        ++batches;
        mInputs.clear();
        mRanges.clear();
        mPolygons.clear();
        mDestinations.clear();
        mSurfaces.clear();
        mVisibleNodes.clear();
        mVisibleDestinations.clear();
    }

private:
    struct VisibleDestination {
        BakedMaterialStore::Destination material;
        VisibilityMask::Data* mask;
        BakeTiming::Worker* timings;
        VisibleMaterialFile::MirrorWidths mirrorWidths;
    };

    void packVisible(const BakeVisibleNode& visible, const float3& center, int3 cell,
                     std::span<const Polygon> polygons) {
        auto& node = mVisibleNodes.emplace_back();
        node.offset = static_cast<uint32_t>(mSurfaces.size());
        node.count = static_cast<uint32_t>(polygons.size());
        node.seed = VisibilityMaskBake::nodeSeed(cell, visible.level);
        for (int axis = 0; axis < 3; ++axis)
            node.cellCenter[axis] = center[axis];
        if (visible.mask) {
            MaskRay::build(polygons, center, mTree);
            mSourceOrder.resize(polygons.size());
            std::iota(mSourceOrder.begin(), mSourceOrder.end(), 0u);
            std::stable_sort(mSourceOrder.begin(), mSourceOrder.end(), [&](uint32_t a, uint32_t b) {
                return VisibilityMaskBake::sourceOrder(polygons[a].triRef, polygons[b].triRef);
            });
        }
        float3 normalSums[VISIBLE_LOBE_COUNT]{};
        float normalAreas[VISIBLE_LOBE_COUNT]{};
        for (size_t i = 0; i < polygons.size(); ++i) {
            auto& surface = mSurfaces.emplace_back();
            const auto& input = visible.inputs[i];
            for (int axis = 0; axis < 3; ++axis) {
                surface.normalArea[axis] = input.normal[axis];
                surface.baseColorRoughness[axis] = input.baseColor[axis];
            }
            surface.normalArea[3] = input.area;
            surface.baseColorRoughness[3] = input.specular.g;
            surface.metalness = input.specular.b;
            surface.lobePair = accumulateVisibleView(input, normalSums, normalAreas, node.cellCenter[3]);
            if (visible.mask) {
                const auto& entry = mTree[i];
                for (int axis = 0; axis < 3; ++axis) {
                    surface.lower[axis] = entry.lower[axis];
                    surface.upper[axis] = entry.upper[axis];
                }
                surface.subtreeSize = entry.size;
                surface.polygonIndex = entry.polygon;
                surface.sortedIndex = mSourceOrder[i];
                for (uint32_t fan = 1; fan + 1 < polygons[i].count; ++fan)
                    surface.fanAreas[fan - 1] = static_cast<float>(VisibilityMaskBake::triangleArea(polygons[i], fan));
            }
        }
        for (size_t k = 0; k < VISIBLE_LOBE_COUNT; ++k) {
            if (normalAreas[k] <= 0.0f) continue;
            const auto direction = safeNormalize(normalSums[k]);
            const auto basis = orthonormal_basis(safeNormalize(direction));
            for (int axis = 0; axis < 3; ++axis) {
                node.directions[k][axis] = direction[axis];
                node.rasterU[k][axis] = basis.u[axis];
                node.rasterW[k][axis] = basis.w[axis];
            }
            node.directions[k][3] = normalAreas[k];
        }
        mVisibleDestinations.push_back({visible.material, visible.mask, visible.timings, visible.mirrorWidths});
    }

    std::shared_ptr<Device> mDevice;
    std::vector<SlangProjectionInput> mInputs;
    std::vector<SlangPolygonRange> mRanges;
    std::vector<SlangPolygonInput> mPolygons;
    std::vector<VoxelData*> mDestinations;
    std::vector<std::array<float, OCTA_COUNT>> mPrimitiveResults;
    std::vector<SlangPolygonResult> mPolygonResults;
    std::vector<SlangVisibleNode> mVisibleNodes;
    std::vector<SlangVisibleSurface> mSurfaces;
    std::vector<VisibleDestination> mVisibleDestinations;
    std::vector<VisibleMaterialFile::Data> mMaterialResults;
    std::vector<VisibilityMask::Data> mMaskResults;
    std::vector<SlangMaskStats> mMaskStats;
    std::vector<uint32_t> mSourceOrder;
    std::vector<MaskRay::Node> mTree;
};
