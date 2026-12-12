#pragma once
#include "Falcor.h"

enum class MountainLOD : uint32_t { Fine, MeanOnly, Filtered };
FALCOR_ENUM_INFO(MountainLOD, {{MountainLOD::Fine, "fine"}, {MountainLOD::MeanOnly, "meanOnly"}, {MountainLOD::Filtered, "filtered"}});
FALCOR_ENUM_REGISTER(MountainLOD);

/** A native, fixed-LOD parameter grid. All LODs share bounds and a world-space noise lattice. */
class MountainGPISVolume
{
public:
    enum class Format { Mountain, MeshSdf };
    MountainGPISVolume(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, MountainLOD lod,
                       Format format = Format::Mountain);
    void bind(const Falcor::ShaderVar& field, bool suppressNoise = false, bool directionalKernel = true) const;
    const Falcor::AABB& bounds() const { return mBounds; }
    Falcor::int3 cells() const { return mCells; }
    float voxelSize() const { return mVoxelSize; }
    float latticeSpacing() const { return mLatticeSpacing; }
    float kernelRadiusInEll() const { return mKernelRadiusInEll; }
    bool hasSpatialFit() const { return bool(mpSpatialPrecision); }

private:
    Falcor::ref<Falcor::Texture> mpMean, mpSigma, mpEll;
    Falcor::ref<Falcor::Buffer> mpSpatialPrecision;
    Falcor::AABB mBounds;
    Falcor::int3 mCells;
    Falcor::float2 mFineParameters;
    float mVoxelSize, mLatticeSpacing, mKernelRadiusInEll, mMinEll, mMaxEll;
};
