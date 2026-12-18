#include "MountainGPISVolume.h"
#include "DensityGridUtils.h"
#include "MeshSDFBake.h"
#include <slang-gfx.h>
#include <fstream>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/tools/Dense.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

using namespace Falcor;

namespace
{
ref<Buffer> loadPrecision(ref<Device> device, openvdb::io::File& file, const openvdb::FloatGrid& mean,
                          bool multiscale, bool second = false)
{
    FALCOR_CHECK(mean.metaValue<int32_t>("gpis.spatialVersion") == 1, "Unsupported directional GPIS version.");
    const auto box = mean.evalActiveVoxelBoundingBox();
    FALCOR_CHECK(box.volume() <= INT32_MAX, "Directional kernel grid exceeds 32-bit addressing.");
    auto read = [&](const char* name)
    {
        auto grid = openvdb::gridPtrCast<openvdb::Vec3SGrid>(file.readGrid(name));
        FALCOR_CHECK(grid && grid->transform() == mean.transform() && grid->evalActiveVoxelBoundingBox() == box &&
                     grid->activeVoxelCount() == box.volume(), "Invalid directional GPIS grid '{}'.", name);
        return grid;
    };
    auto diagGrid = read(second ? "precision_diag2_L1" : "precision_diag_L1");
    auto offGrid = read(second ? "precision_off2_L1" : "precision_off_L1");
    openvdb::FloatGrid::Ptr split;
    float maxSplit = 0.f;
    if (multiscale)
    {
        FALCOR_CHECK(mean.metaValue<int32_t>("gpis.acfVersion") == 1, "Unsupported multiscale ACF version.");
        maxSplit = mean.metaValue<float>("gpis.acfMaxSplit");
        const float limit = mean["gpis.acfSplitLimit"] ? mean.metaValue<float>("gpis.acfSplitLimit") : MeshSDF::kLegacyAcfSplit;
        split = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("acf_split_L1"));
        FALCOR_CHECK(maxSplit >= 0.f && maxSplit <= limit && limit <= MeshSDF::kMaxAcfSplit &&
                     split && split->transform() == mean.transform() &&
                     split->evalActiveVoxelBoundingBox() == box && split->activeVoxelCount() == box.volume(),
                     "Invalid multiscale ACF field.");
    }
    auto diag = diagGrid->getConstAccessor(), off = offGrid->getConstAccessor();
    struct Precision { float4 diagonal, offDiagonal; };
    std::vector<Precision> data(box.volume());
    auto vec = [](const openvdb::Vec3d& p) { return float4(float(p.x()), float(p.y()), float(p.z()), 0.f); };
    const auto size = box.dim();
    for (auto it = box.begin(); it; ++it)
    {
        const openvdb::Vec3d d(diag.getValue(*it)), o(off.getValue(*it));
        // Sylvester's criterion for the symmetric precision matrix, off-diagonals in xy, xz, yz order.
        const double det = d.x() * d.y() * d.z() + 2. * o.x() * o.y() * o.z() -
                           d.x() * o.z() * o.z() - d.y() * o.y() * o.y() - d.z() * o.x() * o.x();
        FALCOR_CHECK(d.x() > 0. && d.x() * d.y() > o.x() * o.x() && std::isfinite(det) && det > 0.,
                     "Directional GPIS precision must be positive definite.");
        const auto& p = *it;
        auto& packed = data[p.x() + size.x() * (p.y() + size.y() * p.z())];
        packed = {vec(d), vec(o)};
        if (split)
        {
            // Use the spare lane in the existing GPU precision record.
            const float beta = split->tree().getValue(p);
            FALCOR_CHECK(beta >= 0.f && beta <= maxSplit, "Invalid ACF split coefficient.");
            packed.diagonal.w = beta;
        }
    }
    return device->createStructuredBuffer(sizeof(Precision), uint32_t(data.size()), ResourceBindFlags::ShaderResource,
                                          MemoryType::DeviceLocal, data.data());
}
}

MountainGPISVolume::MountainGPISVolume(ref<Device> device, const std::filesystem::path& path, MountainLOD lod, Format format)
    : MountainGPISVolume(device, path, format, lod == MountainLOD::Fine ? nullptr : "mean_L1",
                         lod == MountainLOD::Filtered, format == Format::MeshSdf)
{}

MountainGPISVolume::MountainGPISVolume(ref<Device> device, const std::filesystem::path& path, CloudLOD lod)
    : MountainGPISVolume(device, path, Format::Cloud,
                         lod == CloudLOD::Fine ? nullptr : lod == CloudLOD::Point ? "point_L1" :
                         lod == CloudLOD::Average ? "average_L1" :
                         lod == CloudLOD::AverageCalibrated ? "average_calibrated_L1" :
                         lod == CloudLOD::Calibrated ? "mean_calibrated_L1" : "mean_L1",
                         lod == CloudLOD::Isotropic || lod == CloudLOD::Directional || lod == CloudLOD::Calibrated,
                         lod == CloudLOD::Directional || lod == CloudLOD::Calibrated)
{}

// GPC1 is the little-endian, x-fastest layout from BakeSpatialCloud.py.
// Only the normalized mean and mixing angle vary across the volume.
void MountainGPISVolume::loadCloudGrid(ref<Device> device, const std::filesystem::path& path)
{
    struct Header
    {
        uint32_t magic, size[3];
        float origin[3], step, shortEll, longEll, amplitude;
    } h = {};
    static_assert(sizeof(Header) == 44);
    std::ifstream file(path, std::ios::binary);
    FALCOR_CHECK(file.read(reinterpret_cast<char*>(&h), sizeof(h)) && h.magic == 0x31435047,
                 "Invalid GPC1 cloud header in '{}'.", path);
    const auto maxDim = device->getGfxDevice()->getDeviceInfo().limits.maxTextureDimension3D;
    size_t count = 1;
    for (int i = 0; i < 3; ++i)
    {
        FALCOR_CHECK(h.size[i] >= 2 && h.size[i] <= maxDim, "Invalid GPC1 dimensions in '{}'.", path);
        mCells[i] = int(h.size[i]) - 1;
        mBounds.minPoint[i] = h.origin[i];
        count *= h.size[i];
    }
    FALCOR_CHECK(std::filesystem::file_size(path) == sizeof(h) + 2 * count * sizeof(float),
                 "Expected two full GPC1 grids in '{}'.", path);
    mVoxelSize = h.step;
    mBounds.maxPoint = mBounds.minPoint + float3(mCells) * h.step;
    mFineParameters = float2(h.amplitude, h.shortEll);
    mMinEll = h.shortEll;
    mMaxEll = h.longEll;
    mKernelRadiusInEll = 3.f;
    mLatticeSpacing = .5f * mMinEll;
    FALCOR_CHECK(all(isfinite(mBounds.minPoint)) && all(isfinite(mBounds.maxPoint)) && all(mBounds.extent() > 0.f) &&
                 std::isfinite(h.amplitude) && h.amplitude > 0.f && std::isfinite(h.longEll) &&
                 mLatticeSpacing > 0.f && h.shortEll <= h.longEll, "Invalid GPC1 geometry or kernel in '{}'.", path);
    std::vector<float> data(count);
    auto upload = [&]() {
        return device->createTexture3D(h.size[0], h.size[1], h.size[2], ResourceFormat::R32Float, 1, data.data(),
                                       ResourceBindFlags::ShaderResource);
    };
    auto readChannel = [&]() {
        file.read(reinterpret_cast<char*>(data.data()), count * sizeof(float));
        FALCOR_CHECK(file.good(), "Cannot read GPC1 channel in '{}'.", path);
    };
    readChannel();
    for (float& u : data)
    {
        u *= h.amplitude;
        FALCOR_CHECK(std::isfinite(u), "Non-finite GPC1 mean in '{}'.", path);
    }
    mpMean = upload();
    readChannel();
    bool hasLong = false;
    for (float angle : data)
    {
        FALCOR_CHECK(angle >= 0.f && angle <= 1.5707964f, "Invalid GPC1 mixing angle in '{}'.", path);
        hasLong |= angle > 0.f;
    }
    if (hasLong) mpCloudAngle = upload();
    else mMaxEll = mMinEll;
    mFixedCloudGrid = true;
}

MountainGPISVolume::MountainGPISVolume(ref<Device> device, const std::filesystem::path& path, Format format,
                                       const char* meanName, bool filtered, bool directional)
{
    if (format == Format::Cloud && path.extension() == ".cloudpair")
    {
        loadCloudGrid(device, path);
        return;
    }
    openvdb::initialize();
    openvdb::io::File file(path.string());
    file.open();
    const bool meshSdf = format == Format::MeshSdf;
    const char* fineName = meshSdf ? "sdf" : "mean_L0";
    const auto meta = file.readGridMetadata(fineName);
    const std::string prefix = meshSdf ? "gpis." : format == Format::Cloud ? "cloud." : "mountain.";
    FALCOR_CHECK(meta && meta->metaValue<int32_t>(prefix + (meshSdf ? "lodVersion" : "version")) == 1,
                 "Unsupported baked GPIS version in '{}'.", path);
    mFineParameters = float2(meta->metaValue<float>(prefix + (meshSdf ? "fineSigma" : "sigma")),
                             meta->metaValue<float>(prefix + (meshSdf ? "fineEll" : "ell")));
    const float storedSpacing = meta->metaValue<float>(prefix + "latticeSpacing");
    mKernelRadiusInEll = meta->metaValue<float>(prefix + "kernelRadiusInEll");
    mMaxEll = meta->metaValue<float>(prefix + "maxEll");
    mMinEll = meta->metaValue<float>(prefix + "minEll");
    // Legacy files stored a spacing relative to the fine prior. Use one lattice
    // across all levels, respecting an explicit ratio on new mountain bakes.
    const float ratio = (*meta)[prefix + "latticeSpacingInEll"] ? meta->metaValue<float>(prefix + "latticeSpacingInEll") : .5f;
    mLatticeSpacing = ratio * mMinEll;
    FALCOR_CHECK(all(isfinite(mFineParameters)) && mFineParameters.x >= 0.f && std::isfinite(mMaxEll) &&
                 mMinEll > 0.f && mMinEll <= mFineParameters.y && mFineParameters.y <= mMaxEll &&
                 std::isfinite(storedSpacing) && storedSpacing > 0.f && std::isfinite(mLatticeSpacing) && mLatticeSpacing > 0.f &&
                 std::isfinite(mKernelRadiusInEll) && mKernelRadiusInEll > 0.f, "Invalid GPIS kernel metadata in '{}'.", path);

    const auto mean = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(meanName ? meanName : fineName));
    FALCOR_CHECK(mean && mean->transform().isLinear(), "Expected a native float mean grid in '{}'.", path);
    const auto box = mean->evalActiveVoxelBoundingBox();
    const auto size = box.dim();
    const auto& transform = mean->transform();
    const auto origin = transform.indexToWorld(box.min());
    mVoxelSize = float(transform.voxelSize().x());
    FALCOR_CHECK(mVoxelSize > 0.f && std::isfinite(mVoxelSize), "Invalid GPIS voxel width in '{}'.", path);
    const auto maxDim = device->getGfxDevice()->getDeviceInfo().limits.maxTextureDimension3D;
    for (int axis = 0; axis < 3; ++axis)
    {
        openvdb::Vec3d basis(0.0);
        basis[axis] = 1.0;
        const auto step = transform.baseMap()->applyJacobian(basis);
        FALCOR_CHECK((step - basis * double(mVoxelSize)).length() < 1.e-5 * mVoxelSize &&
                     box.min()[axis] == 0 && size[axis] >= 2 && uint32_t(size[axis]) <= maxDim,
                     "GPIS grid must be axis-aligned, isotropic and fit a 3D texture (axis {}, dimension {}).", axis, size[axis]);
        mCells[axis] = size[axis] - 1;
        mBounds.minPoint[axis] = float(origin[axis]);
    }
    mBounds.maxPoint = mBounds.minPoint + float3(mCells) * mVoxelSize;
    const auto extent = mBounds.extent();
    const double longestFlight = std::hypot(double(extent.x), double(extent.y), double(extent.z));
    FALCOR_CHECK(all(isfinite(mBounds.minPoint)) && all(isfinite(mBounds.maxPoint)) &&
                 (longestFlight + double(mKernelRadiusInEll) * mMaxEll) / mLatticeSpacing < 8388608.,
                 "GPIS bounds exceed float lattice precision in '{}'.", path);

    auto upload = [&](const openvdb::FloatGrid::Ptr& grid, float minValue, float maxValue) {
        FALCOR_CHECK(grid && grid->transform() == transform && grid->evalActiveVoxelBoundingBox() == box &&
                     grid->activeVoxelCount() == box.volume(), "Baked GPIS parameter grids must cover the same full node domain.");
        openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(box);
        openvdb::tools::copyToDense(*grid, dense);
        const float* data = dense.data();
        FALCOR_CHECK(std::all_of(data, data + box.volume(), [=](float v) { return v >= minValue && v <= maxValue; }),
                     "Invalid samples in baked GPIS grid '{}'.", grid->getName());
        return device->createTexture3D(size.x(), size.y(), size.z(), ResourceFormat::R32Float, 1, data,
                                       ResourceBindFlags::ShaderResource);
    };
    const float maxFloat = std::numeric_limits<float>::max();
    mpMean = upload(mean, -maxFloat, maxFloat);
    if (filtered)
    {
        mpSigma = upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("sigma_L1")), 0.f, maxFloat);
        mpEll = upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("ell_L1")), mMinEll, mMaxEll);
        if (meshSdf && (*mean)["gpis.signedPhaseVersion"])
        {
            FALCOR_CHECK(mean->metaValue<int32_t>("gpis.signedPhaseVersion") == 1 &&
                         !(*mean)["gpis.spatialVersion"] && !(*mean)["gpis.kernelPairVersion"] &&
                         !(*mean)["gpis.mixtureVersion"] && !(*mean)["gpis.acfVersion"] && mMinEll == mMaxEll,
                         "Signed phase v1 requires a single, constant-length, isotropic lattice.");
            mpPhase = upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("phase_L1")), -1.5707964f, 1.5707964f);
        }
        // Older mesh bakes can be isotropic only. An explicit directional cloud
        // request must always find the fitted tensor field.
        const bool pair = meshSdf && bool((*mean)["gpis.kernelPairVersion"]);
        if (pair)
            FALCOR_CHECK(mean->metaValue<int32_t>("gpis.kernelPairVersion") == 1 && (*mean)["gpis.spatialVersion"] &&
                         (*mean)["gpis.momentFit"] && !(*mean)["gpis.acfVersion"],
                         "A directional kernel pair requires gradient moments, version 1 and no ACF split.");
        if (meshSdf && (*mean)["gpis.mixtureVersion"])
        {
            FALCOR_CHECK(mean->metaValue<int32_t>("gpis.mixtureVersion") == 1 && (*mean)["gpis.spatialVersion"] &&
                         (*mean)["gpis.momentFit"] && (*mean)["gpis.mixtureWeight"] && !pair && !(*mean)["gpis.acfVersion"],
                         "A GP mixture requires version 1, a weight, gradient moments and two single kernels.");
            mMixtureWeight = mean->metaValue<float>("gpis.mixtureWeight");
            FALCOR_CHECK(*mMixtureWeight >= 0.f && *mMixtureWeight <= 1.f, "Invalid GP mixture weight.");
            // An omitted scalar grid aliases the first component, independently for each parameter.
            mpSecondMean = file.hasGrid("mean2_L1")
                ? upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("mean2_L1")), -maxFloat, maxFloat) : mpMean;
            mpSecondSigma = file.hasGrid("sigma2_L1")
                ? upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("sigma2_L1")), 0.f, maxFloat) : mpSigma;
        }
        if (directional && (!meshSdf || (*mean)["gpis.spatialVersion"]))
        {
            mGradientMoments = meshSdf && bool((*mean)["gpis.momentFit"]);
            mMultiscaleACF = meshSdf && bool((*mean)["gpis.acfVersion"]);
            FALCOR_CHECK(!mMultiscaleACF || mGradientMoments, "Multiscale ACF requires gradient moments.");
            mpSpatialPrecision = loadPrecision(device, file, *mean, mMultiscaleACF);
            if (pair || hasMixture()) mpSecondPrecision = loadPrecision(device, file, *mean, false, true);
        }
    }
}

void MountainGPISVolume::bind(const ShaderVar& field, bool suppressNoise, bool directionalKernel, bool multiscale) const
{
    field["boundsMin"] = mBounds.minPoint;
    field["boundsMax"] = mBounds.maxPoint;
    field["clipLevels"][0] = float4(mBounds.minPoint, mVoxelSize);
    field["mountainCells"] = mCells;
    field["mountainParameters"] = suppressNoise ? float2(0.f, mFineParameters.y) : mFineParameters;
    field["mountainMean"] = mpMean;
    field["mountainFitted"] = uint32_t(mpSigma && !suppressNoise);
    field["mountainSigma"] = mpSigma ? mpSigma : mpMean;
    field["mountainEll"] = mpEll ? mpEll : mpMean;
    if (mpCloudAngle) field["cloudAngle"] = mpCloudAngle;
    if (mpPhase) field["signedPhase"] = mpPhase;
    if (hasSpatialFit())
    {
        field["spatialPrecision"] = mpSpatialPrecision;
        if (hasMixture() || (hasKernelPair() && directionalKernel && multiscale))
            field["secondPrecision"] = mpSecondPrecision;
        if (hasMixture())
        {
            field["mixtureWeight"] = mixtureWeight();
            field["secondMean"] = mpSecondMean;
            field["secondSigma"] = mpSecondSigma;
        }
        field["spatialEnabled"] = uint32_t(directionalKernel && !suppressNoise);
        field["spatialEllBounds"] = float2(mMinEll, mMaxEll);
    }
    field["clipCount"] = 1;
    field["clipFirstLevel"] = 0;
    field["octreeNodeCount"] = 0u;
    field["octreeMaxLength"] = mMaxEll;
}
