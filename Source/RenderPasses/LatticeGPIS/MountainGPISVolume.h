#pragma once
#include "Falcor.h"
#include <optional>

enum class MountainLOD : uint32_t { Fine, MeanOnly, Filtered };
FALCOR_ENUM_INFO(MountainLOD, {{MountainLOD::Fine, "fine"}, {MountainLOD::MeanOnly, "meanOnly"}, {MountainLOD::Filtered, "filtered"}});
FALCOR_ENUM_REGISTER(MountainLOD);

enum class CloudLOD : uint32_t { Fine, Point, Average, Isotropic, Directional, Calibrated, AverageCalibrated };
FALCOR_ENUM_INFO(CloudLOD, {{CloudLOD::Fine, "fine"}, {CloudLOD::Point, "point"}, {CloudLOD::Average, "average"},
                           {CloudLOD::Isotropic, "isotropic"}, {CloudLOD::Directional, "directional"},
                           {CloudLOD::Calibrated, "calibrated"}, {CloudLOD::AverageCalibrated, "averageCalibrated"}});
FALCOR_ENUM_REGISTER(CloudLOD);

/** A native, fixed-LOD parameter grid. All LODs share bounds and a world-space noise lattice. */
class MountainGPISVolume
{
public:
    enum class Format { Mountain, MeshSdf, Cloud };
    MountainGPISVolume(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, MountainLOD lod,
                       Format format = Format::Mountain);
    MountainGPISVolume(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, CloudLOD lod);
    void bind(const Falcor::ShaderVar& field, bool suppressNoise = false, bool directionalKernel = true,
              bool multiscale = true) const;
    const Falcor::AABB& bounds() const { return mBounds; }
    Falcor::int3 cells() const { return mCells; }
    float voxelSize() const { return mVoxelSize; }
    float latticeSpacing() const { return mLatticeSpacing; }
    float minEll() const { return mMinEll; }
    float maxEll() const { return mMaxEll; }
    float kernelRadiusInEll() const { return mKernelRadiusInEll; }
    bool hasSpatialFit() const { return bool(mpSpatialPrecision); }
    bool isFixedCloudGrid() const { return mFixedCloudGrid; }
    bool hasCloudPair() const { return bool(mpCloudAngle); }
    bool hasSignedPhase() const { return bool(mpPhase); }
    bool hasGradientMoments() const { return mGradientMoments; }
    bool hasMixture() const { return mMixtureWeight.has_value(); }
    float mixtureWeight() const { return mMixtureWeight.value_or(1.f); }
    bool hasKernelPair() const { return bool(mpSecondPrecision) && !hasMixture(); }
    bool hasMultiscaleACF() const { return mMultiscaleACF || hasKernelPair(); }

private:
    MountainGPISVolume(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, Format format,
                       const char* meanName, bool filtered, bool directional);
    void loadCloudGrid(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path);
    bool mFixedCloudGrid = false;
    Falcor::ref<Falcor::Texture> mpCloudAngle;
    Falcor::ref<Falcor::Texture> mpMean, mpSigma, mpEll, mpPhase;
    Falcor::ref<Falcor::Texture> mpSecondMean, mpSecondSigma;
    Falcor::ref<Falcor::Buffer> mpSpatialPrecision, mpSecondPrecision;
    std::optional<float> mMixtureWeight;
    bool mGradientMoments = false;
    bool mMultiscaleACF = false;
    Falcor::AABB mBounds;
    Falcor::int3 mCells;
    Falcor::float2 mFineParameters;
    float mVoxelSize, mLatticeSpacing, mKernelRadiusInEll, mMinEll, mMaxEll;
};
