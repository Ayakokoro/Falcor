#pragma once

#include "BakeTiming.h"
#include "PolygonGenerator.h"
#include "SlangProjection.h"

// Adapt the existing CPU bake records to the shader ABI. Only fitted ellipsoids
// cross the device boundary. Keep the GLM matrix's column-major storage local.
inline auto makeSlangProjector(uint32_t sampleFrequency)
{
    static_assert(OCTA_RES == 4 && OCTA_SAMPLES_PER_TEXEL == 4,
                  "Keep the CPU and Slang octahedral sampling layouts in sync.");
    auto device = std::make_shared<SlangProjection>(std::max(1u, sampleFrequency));
    return [device](std::span<VoxelData> voxels, std::span<const PolygonGenerator::BFSNodeInfo> nodes) {
        const auto start = BakeTiming::Clock::now();
        std::vector<SlangProjectionInput> inputs;
        std::vector<OctahedralFunc*> destinations;
        std::vector<std::array<float, OCTA_COUNT>> results;
        inputs.reserve(SlangProjection::batchCapacity);
        destinations.reserve(SlangProjection::batchCapacity);
        size_t projected = 0, batches = 0;

        for (size_t i = 0; i < voxels.size();)
        {
            inputs.clear();
            destinations.clear();
            for (; i < voxels.size() && inputs.size() < SlangProjection::batchCapacity; ++i)
            {
                if (!voxels[i].isSolid()) continue;
                const auto& ellipsoid = voxels[i].ellipsoid;
                SlangProjectionInput input{};
                for (int row = 0; row < 3; ++row)
                {
                    input.center[row] = ellipsoid.center[row];
                    input.cell[row] = nodes[i].cellInt[row];
                    for (int column = 0; column < 3; ++column)
                        input.matrix[row][column] = ellipsoid.B[column][row];
                }
                inputs.push_back(input);
                destinations.push_back(&voxels[i].primitiveProjAreaFunc);
            }
            if (inputs.empty()) break;
            results.resize(inputs.size());
            device->compute(inputs, results);
            for (size_t j = 0; j < results.size(); ++j)
                std::copy(results[j].begin(), results[j].end(), destinations[j]->coefficients);
            projected += results.size();
            ++batches;
        }
        std::cout << "  [Slang] primitive projection: " << projected << " nodes, " << batches
                  << " batches, wall=" << BakeTiming::secondsSince(start) << " s\n";
    };
}
