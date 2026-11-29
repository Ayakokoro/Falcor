#pragma once

#include "BakeProjection.h"
#include "BakeTiming.h"
#include "SlangProjection.h"

#include <algorithm>
#include <mutex>
#include <vector>

class SlangBakeProjection final : public BakeProjectionBatch {
    struct Device {
        explicit Device(uint32_t frequency) : projection(frequency) {}
        SlangProjection projection;
        std::mutex dispatchMutex;
    };

public:
    static BakeProjectionFactory makeFactory(uint32_t frequency) {
        auto device = std::make_shared<Device>(frequency);
        return [device] { return std::make_unique<SlangBakeProjection>(device); };
    }

    explicit SlangBakeProjection(std::shared_ptr<Device> device)
        : BakeProjectionBatch(SlangProjection::polygonCapacity), mDevice(std::move(device)) {}

    void add(VoxelData& voxel, int3 cell, std::span<const Polygon> polygons) override {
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
                packed.normalArea[axis] = polygon.normal[axis];
            // The CPU reference computes area from the original cell-space vertices.
            packed.normalArea[3] = polygon.calcArea();
        }
        mDestinations.push_back(&voxel);
    }

    void flush() override {
        if (mInputs.empty()) return;
        mPrimitiveResults.resize(mInputs.size());
        mPolygonResults.resize(mInputs.size());
        {
            // Workers may prepare the next batch while another uses the single GPU queue.
            std::lock_guard lock(mDevice->dispatchMutex);
            const auto start = BakeTiming::Clock::now();
            mDevice->projection.compute(mInputs, mPrimitiveResults);
            mDevice->projection.computePolygons(mRanges, mPolygons, mPolygonResults);
            dispatchSeconds += BakeTiming::secondsSince(start);
        }
        for (size_t i = 0; i < mInputs.size(); ++i) {
            auto& voxel = *mDestinations[i];
            std::ranges::copy(mPrimitiveResults[i], voxel.primitiveProjAreaFunc.coefficients);
            std::ranges::copy(mPolygonResults[i].visible, voxel.polygonsProjAreaFunc.coefficients);
            std::ranges::copy(mPolygonResults[i].total, voxel.totalProjAreaFunc.coefficients);
        }
        projected += mInputs.size();
        ++batches;
        mInputs.clear();
        mRanges.clear();
        mPolygons.clear();
        mDestinations.clear();
    }

private:
    std::shared_ptr<Device> mDevice;
    std::vector<SlangProjectionInput> mInputs;
    std::vector<SlangPolygonRange> mRanges;
    std::vector<SlangPolygonInput> mPolygons;
    std::vector<VoxelData*> mDestinations;
    std::vector<std::array<float, OCTA_COUNT>> mPrimitiveResults;
    std::vector<SlangPolygonResult> mPolygonResults;
};
