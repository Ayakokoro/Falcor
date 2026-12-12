#include "MountainGPISVolume.h"
#include "DensityGridUtils.h"
#include <slang-gfx.h>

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
ref<Buffer> loadPrecision(ref<Device> device, openvdb::io::File& file, const openvdb::FloatGrid& mean)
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
    auto diagGrid = read("precision_diag_L1"), offGrid = read("precision_off_L1");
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
        data[p.x() + size.x() * (p.y() + size.y() * p.z())] = {vec(d), vec(o)};
    }
    return device->createStructuredBuffer(sizeof(Precision), uint32_t(data.size()), ResourceBindFlags::ShaderResource,
                                          MemoryType::DeviceLocal, data.data());
}
}

MountainGPISVolume::MountainGPISVolume(ref<Device> device, const std::filesystem::path& path, MountainLOD lod, Format format)
{
    openvdb::initialize();
    openvdb::io::File file(path.string());
    file.open();
    const bool meshSdf = format == Format::MeshSdf;
    const char* fineName = meshSdf ? "sdf" : "mean_L0";
    const auto meta = file.readGridMetadata(fineName);
    FALCOR_CHECK(meta && meta->metaValue<int32_t>(meshSdf ? "gpis.lodVersion" : "mountain.version") == 1,
                 "Unsupported baked GPIS version in '{}'.", path);
    const std::string prefix = meshSdf ? "gpis." : "mountain.";
    mFineParameters = float2(meta->metaValue<float>(prefix + (meshSdf ? "fineSigma" : "sigma")),
                             meta->metaValue<float>(prefix + (meshSdf ? "fineEll" : "ell")));
    mLatticeSpacing = meta->metaValue<float>(prefix + "latticeSpacing");
    mKernelRadiusInEll = meta->metaValue<float>(prefix + "kernelRadiusInEll");
    mMaxEll = meta->metaValue<float>(prefix + "maxEll");
    mMinEll = meta->metaValue<float>(prefix + "minEll");
    FALCOR_CHECK(all(isfinite(mFineParameters)) && mFineParameters.x >= 0.f && std::isfinite(mMaxEll) &&
                 mMinEll > 0.f && mMinEll <= mFineParameters.y && mFineParameters.y <= mMaxEll &&
                 std::isfinite(mLatticeSpacing) && mLatticeSpacing > 0.f &&
                 std::isfinite(mKernelRadiusInEll) && mKernelRadiusInEll > 0.f, "Invalid mountain GP kernel metadata in '{}'.", path);

    const auto mean = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(lod == MountainLOD::Fine ? fineName : "mean_L1"));
    FALCOR_CHECK(mean && mean->transform().isLinear(), "Expected a native float mean grid in '{}'.", path);
    const auto box = mean->evalActiveVoxelBoundingBox();
    const auto size = box.dim();
    const auto& transform = mean->transform();
    const auto origin = transform.indexToWorld(box.min());
    mVoxelSize = float(transform.voxelSize().x());
    FALCOR_CHECK(mVoxelSize > 0.f && std::isfinite(mVoxelSize), "Invalid mountain GP voxel width in '{}'.", path);
    const auto maxDim = device->getGfxDevice()->getDeviceInfo().limits.maxTextureDimension3D;
    for (int axis = 0; axis < 3; ++axis)
    {
        openvdb::Vec3d basis(0.0);
        basis[axis] = 1.0;
        const auto step = transform.baseMap()->applyJacobian(basis);
        FALCOR_CHECK((step - basis * double(mVoxelSize)).length() < 1.e-5 * mVoxelSize &&
                     box.min()[axis] == 0 && size[axis] >= 2 && uint32_t(size[axis]) <= maxDim,
                     "Mountain grid must be axis-aligned, isotropic and fit a 3D texture (axis {}, dimension {}).", axis, size[axis]);
        mCells[axis] = size[axis] - 1;
        mBounds.minPoint[axis] = float(origin[axis]);
    }
    mBounds.maxPoint = mBounds.minPoint + float3(mCells) * mVoxelSize;
    const auto extent = mBounds.extent();
    const double longestFlight = std::hypot(double(extent.x), double(extent.y), double(extent.z));
    FALCOR_CHECK(all(isfinite(mBounds.minPoint)) && all(isfinite(mBounds.maxPoint)) &&
                 (longestFlight + double(mKernelRadiusInEll) * mMaxEll) / mLatticeSpacing < 8388608.,
                 "Mountain GP bounds exceed float lattice precision in '{}'.", path);

    auto upload = [&](const openvdb::FloatGrid::Ptr& grid, float minValue, float maxValue) {
        FALCOR_CHECK(grid && grid->transform() == transform && grid->evalActiveVoxelBoundingBox() == box &&
                     grid->activeVoxelCount() == box.volume(), "Baked mountain parameter grids must cover the same full node domain.");
        openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(box);
        openvdb::tools::copyToDense(*grid, dense);
        const float* data = dense.data();
        FALCOR_CHECK(std::all_of(data, data + box.volume(), [=](float v) { return v >= minValue && v <= maxValue; }),
                     "Invalid samples in baked mountain grid '{}'.", grid->getName());
        return device->createTexture3D(size.x(), size.y(), size.z(), ResourceFormat::R32Float, 1, data,
                                       ResourceBindFlags::ShaderResource);
    };
    const float maxFloat = std::numeric_limits<float>::max();
    mpMean = upload(mean, -maxFloat, maxFloat);
    if (lod == MountainLOD::Filtered)
    {
        mpSigma = upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("sigma_L1")), 0.f, maxFloat);
        mpEll = upload(openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid("ell_L1")), mMinEll, mMaxEll);
        if (meshSdf && (*mean)["gpis.spatialVersion"])
            mpSpatialPrecision = loadPrecision(device, file, *mean);
    }
}

void MountainGPISVolume::bind(const ShaderVar& field, bool suppressNoise, bool directionalKernel) const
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
    if (hasSpatialFit())
    {
        field["spatialPrecision"] = mpSpatialPrecision;
        field["spatialEnabled"] = uint32_t(directionalKernel && !suppressNoise);
        field["spatialEllBounds"] = float2(mMinEll, mMaxEll);
    }
    field["clipCount"] = 1;
    field["clipFirstLevel"] = 0;
    field["octreeNodeCount"] = 0u;
    field["octreeMaxLength"] = mMaxEll;
}
