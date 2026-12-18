#pragma once
#include "MeshClipmap.h"

struct UnifiedGPISParameters
{
    float surfaceAmplitude = 0.02f;
    float surfaceLength = 0.2f;
    float cloudAmplitude = 0.095f;
    float cloudLength = 0.14f;
    float extinctionScale = 1.f;
    float densityWorldScale = 1.f;
    Falcor::float3 densityTranslation = Falcor::float3(0.f);
    float blendWidth = 0.05f;
    bool surfaceEnabled = true;
    bool cloudEnabled = true;
    bool densityFirst = false; ///< Store (terrain distance, VDB density) before decoding.
    bool cloudStationaryLUT = false; ///< Fit the homogeneous first-passage curve at each cloud node.

    bool operator==(const UnifiedGPISParameters& rhs) const;
};

namespace UnifiedGPISField
{
Falcor::ref<Falcor::Buffer> createMeanTable(Falcor::ref<Falcor::Device> device, bool cloudStationaryLUT);
/** Pack GPIS parameters or the two raw inputs on exactly the same world-space lattice. */
std::unique_ptr<MeshClipmap> create(Falcor::ref<Falcor::Device> device, std::shared_ptr<const MeshDistanceField> mesh,
                                    const std::filesystem::path& densityFile, const std::string& gridName,
                                    uint32_t resolution, uint32_t levelCount, const UnifiedGPISParameters& params);
}
