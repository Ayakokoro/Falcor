#pragma once
#include "Falcor.h"

enum class MountainLOD : uint32_t { Fine, MeanOnly, Filtered };
FALCOR_ENUM_INFO(MountainLOD, {{MountainLOD::Fine, "fine"}, {MountainLOD::MeanOnly, "meanOnly"}, {MountainLOD::Filtered, "filtered"}});
FALCOR_ENUM_REGISTER(MountainLOD);

/** A native, fixed-LOD parameter grid. All LODs share bounds and a world-space noise lattice. */
class MountainGPISVolume
{
public:
    MountainGPISVolume(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, MountainLOD lod);
    void bind(const Falcor::ShaderVar& field) const;
    const Falcor::AABB& bounds() const { return mBounds; }
    float voxelSize() const { return mVoxelSize; }
    float latticeSpacing() const { return mLatticeSpacing; }
    float kernelRadiusInEll() const { return mKernelRadiusInEll; }

private:
    Falcor::ref<Falcor::Texture> mpMean, mpSigma, mpEll;
    Falcor::AABB mBounds;
    Falcor::int3 mCells;
    Falcor::float2 mFineParameters;
    float mVoxelSize, mLatticeSpacing, mKernelRadiusInEll, mMaxEll;
};
