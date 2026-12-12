#include "SdfField.h"
#include "Core/Pass/ComputePass.h"
#include <slang-gfx.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/openvdb.h>
#include <openvdb/tools/Dense.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

using namespace Falcor;

namespace
{
float3 toFloat3(const openvdb::Vec3d& v)
{
    return float3(float(v.x()), float(v.y()), float(v.z()));
}
}

SdfField::SdfField(ref<Device> device, const std::filesystem::path& path, const std::string& gridName, bool coarse) : mPath(path)
{
    if (path.empty())
    {
        // Original process box; these nodes coincide with every other node in the 0.005 reference bake.
        constexpr uint32_t size = 301;
        constexpr float spacing = 0.01f;
        mWorldOrigin = float3(-1.5f, 1.001f - 1.5f, -1.5f);
        mBounds = AABB(mWorldOrigin, mWorldOrigin + float3((size - 1) * spacing));
        mIndexMax = int3(size - 1);
        for (int i = 0; i < 3; ++i) mWorldToIndex[i][i] = 1.f / spacing;
        mpValues = device->createTexture3D(size, size, size, ResourceFormat::R32Float, 1, nullptr,
                                           ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
        auto bake = ComputePass::create(device, "RenderPasses/LatticeGPIS/BakeShaderball.cs.slang");
        auto vars = bake->getRootVar();
        vars["gValues"] = mpValues;
        vars["gOrigin"] = mWorldOrigin;
        vars["gSpacing"] = spacing;
        vars["gSize"] = size;
        bake->execute(device->getRenderContext(), uint3(size));
        return;
    }

    if (hasExtension(path, "gpis"))
    {
        mpTabulated = std::make_unique<TabulatedGPIS>(device, path);
        mBounds = mpTabulated->bounds();
        return;
    }
    openvdb::initialize();
    openvdb::io::File file(path.string());
    file.open();
    FALCOR_CHECK(file.hasGrid(gridName), "LatticeGPIS: no grid '{}' in '{}'.", gridName, path);
    if (gridName == "sdf" && file.hasGrid("mat_albedo"))
        mHasMaterial = bool((*file.readGridMetadata("mat_albedo"))["material_version"]);
    if (gridName == "sdf" && (*file.readGridMetadata("sdf"))["gpis.lodVersion"])
    {
        mCoarseSpacing = float(file.readGridMetadata("mean_L1")->voxelSize().x());
        FALCOR_CHECK(std::isfinite(mCoarseSpacing) && mCoarseSpacing > 0.f, "Invalid coarse voxel spacing in '{}'.", path);
        FALCOR_CHECK(!mHasMaterial || file.hasGrid("mat_albedo_L1"), "Missing coarse GPIS material in '{}'.", path);
        file.close();
        mBounds = level(device, coarse)->bounds();
        return;
    }
    auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(file.readGrid(gridName));
    file.close();
    FALCOR_CHECK(grid && !grid->empty(), "LatticeGPIS: '{}' in '{}' must be a nonempty float grid.", gridName, path);
    const auto& transform = grid->transform();
    FALCOR_CHECK(transform.isLinear(), "LatticeGPIS: grid '{}' must have an affine index-to-world transform.", gridName);

    const auto box = grid->evalActiveVoxelBoundingBox();
    const auto dim = box.dim();
    const int maxSize = int(device->getGfxDevice()->getDeviceInfo().limits.maxTextureDimension3D);
    for (int axis = 0; axis < 3; ++axis)
    {
        FALCOR_CHECK(dim[axis] >= 2 && dim[axis] <= maxSize,
                     "LatticeGPIS: the dense extent of grid '{}' is {} x {} x {}, supported axis range is [2, {}].",
                     gridName, dim.x(), dim.y(), dim.z(), maxSize);
        openvdb::Vec3d direction(0.0);
        direction[axis] = 1.0;
        const auto column = transform.baseMap()->applyInverseJacobian(direction);
        for (int row = 0; row < 3; ++row) mWorldToIndex[row][axis] = float(column[row]);
    }
    mIndexMax = int3(dim.x() - 1, dim.y() - 1, dim.z() - 1);
    mWorldOrigin = toFloat3(transform.indexToWorld(box.min().asVec3d()));
    for (int i = 0; i < 8; ++i)
    {
        const openvdb::Vec3d corner((i & 1) ? box.max().x() : box.min().x(),
                                   (i & 2) ? box.max().y() : box.min().y(),
                                   (i & 4) ? box.max().z() : box.min().z());
        mBounds.include(toFloat3(transform.indexToWorld(corner)));
    }

    // Copy inactive tiles and signed interior/background values as well as active band voxels.
    openvdb::tools::Dense<float, openvdb::tools::LayoutXYZ> dense(box);
    openvdb::tools::copyToDense(*grid, dense);
    mpValues = device->createTexture3D(dim.x(), dim.y(), dim.z(), ResourceFormat::R32Float, 1, dense.data());
}

void SdfField::bind(const ShaderVar& var) const
{
    if (mpTabulated) return mpTabulated->bind(var);
    var["values"] = mpValues;
    var["boundsMin"] = mBounds.minPoint;
    var["boundsMax"] = mBounds.maxPoint;
    var["worldOrigin"] = mWorldOrigin;
    var["worldToIndex"] = mWorldToIndex;
    var["indexMax"] = mIndexMax;
}

const MountainGPISVolume* SdfField::level(ref<Device> device, bool coarse)
{
    if (!hasLevels()) return nullptr;
    auto& slot = mLevels[coarse];
    if (!slot)
        slot = std::make_unique<MountainGPISVolume>(device, mPath, coarse ? MountainLOD::Filtered : MountainLOD::Fine,
                                                    MountainGPISVolume::Format::MeshSdf);
    return slot.get();
}

std::shared_ptr<SdfField::Material> SdfField::material(ref<Device> device, bool coarse)
{
    if (!mHasMaterial) return {};
    auto& slot = mMaterials[coarse];
    if (!slot)
    {
        const auto* native = level(device, coarse);
        slot = std::make_shared<Material>(device, mPath, native ? native->cells() : mIndexMax, coarse);
    }
    return slot;
}

SdfField::Material::Material(ref<Device> device, const std::filesystem::path& path, int3 indexMax, bool coarse)
{
    using Grid = openvdb::Vec3SGrid;
    openvdb::io::File file(path.string());
    file.open();
    auto read = [&](std::string name) {
        if (coarse) name += "_L1";
        auto grid = file.hasGrid(name) ? openvdb::gridPtrCast<Grid>(file.readGrid(name)) : nullptr;
        FALCOR_CHECK(grid, "Missing SDF material grid '{}' in '{}'.", name, path);
        return grid;
    };

    const auto area = read("mat_albedo");
    const int version = area->metaValue<int32_t>("material_version");
    mResolution = area->metaValue<int32_t>("material_resolution");
    mLayerAxis = area->metaValue<int32_t>("material_layer_axis");
    const bool legacy = version == 1 && mLayerAxis >= -1 && mLayerAxis <= 2;
    const bool xyz = version == 2 && mLayerAxis == 3;
    FALCOR_CHECK(mResolution > 0 && (legacy || xyz) && !area->empty(), "Invalid SDF material layout in '{}'.", path);
    const auto bbox = area->evalActiveVoxelBoundingBox();
    const auto& transform = area->transform();
    FALCOR_CHECK(transform.isLinear(), "SDF material transform must be linear.");
    // The material cube uses (0,0,0) for the center of the first cell. Check it against the SDF node cube.
    const double width = double(indexMax.x) / mResolution;
    const auto sdfTransform = file.readGridMetadata(coarse ? "mean_L1" : "sdf")->transform().copy();
    for (int axis = 0; axis < 3; ++axis)
    {
        FALCOR_CHECK(bbox.min()[axis] >= 0 && bbox.max()[axis] < mResolution && indexMax[axis] == indexMax.x,
                     "SDF material cells and geometry must share the baked cube in '{}'.", path);
        openvdb::Vec3d endpoint(-0.5);
        endpoint[axis] += mResolution;
        openvdb::Vec3d expected(0.);
        expected[axis] = indexMax[axis];
        FALCOR_CHECK((sdfTransform->worldToIndex(transform.indexToWorld(endpoint)) - expected).length() <= 1.e-4 * width &&
                     sdfTransform->worldToIndex(transform.indexToWorld(openvdb::Vec3d(-0.5))).length() <= 1.e-4 * width,
                     "SDF material transform does not cover the SDF node domain in '{}'.", path);
    }

    std::vector<Grid::Ptr> grids = {area, read("mat_u0"), read("mat_c"), read("mat_bx"), read("mat_by"), read("mat_bz")};
    if (xyz)
        grids.insert(grids.end(), {read("mat_px"), read("mat_py"), read("mat_pz")});
    else if (mLayerAxis >= 0)
        grids.push_back(read("mat_layer"));
    // Base color uses one float4 of (c,bx,by,bz) per channel.
    const uint32_t colorGrids = uint32_t(grids.size());
    uint32_t rowsPerRecord = colorGrids - 1u;
    if ((*area)["material_pbr_version"])
    {
        FALCOR_CHECK(area->metaValue<int32_t>("material_pbr_version") == 1, "Unsupported PBR material version in '{}'.", path);
        mPbrOffset = rowsPerRecord;
        grids.insert(grids.end(), {read("mat_rm"), read("mat_rm_u0"), read("mat_rm_c"),
                                    read("mat_rm_bx"), read("mat_rm_by"), read("mat_rm_bz")});
        if (xyz)
            grids.insert(grids.end(), {read("mat_rm_px"), read("mat_rm_py"), read("mat_rm_pz")});
        else if (mLayerAxis >= 0)
            grids.push_back(read("mat_rm_layer"));
        // One float4 for mean and intercept, two for geometry, up to two for positions.
        rowsPerRecord += 3u + (xyz ? 2u : mLayerAxis >= 0 ? 1u : 0u);
    }
    const uint32_t noiseGrid = uint32_t(grids.size());
    if ((*area)["material_noise_version"])
    {
        FALCOR_CHECK(area->metaValue<int32_t>("material_noise_version") == 1, "Unsupported material noise version in '{}'.", path);
        mNoiseOffset = rowsPerRecord;
        grids.insert(grids.end(), {read("mat_noise_diag"), read("mat_noise_lower")});
        if (hasPBR())
            grids.insert(grids.end(), {read("mat_noise_r"), read("mat_noise_m"), read("mat_noise_rm")});
        rowsPerRecord += hasPBR() ? 4u : 2u;
    }
    std::vector<Grid::ConstAccessor> accessors;
    for (const auto& grid : grids)
    {
        FALCOR_CHECK(grid->transform() == transform && grid->tree().hasSameTopology(area->tree()),
                     "Grid '{}' has a different SDF material cell layout in '{}'.", grid->getName(), path);
        accessors.emplace_back(grid->getConstAccessor());
    }
    // A compact hash table only indexes occupied cells. Record zero holds the asset-wide fallback.
    const auto count = area->activeVoxelCount();
    FALCOR_CHECK(count < (1u << 29) && (count + 1) * rowsPerRecord <= UINT32_MAX, "Too many surface material cells for GPU addressing.");
    uint32_t tableSize = 2;
    while (tableSize < 2 * count) tableSize *= 2;
    mHashMask = tableSize - 1;
    std::vector<uint4> entries(tableSize, uint4(0));
    // Hash entries address float4 rows directly, independent of the optional channels.
    std::vector<float4> records;
    records.reserve((size_t(count) + 1) * rowsPerRecord);
    std::vector<float3> v(grids.size());
    auto pack = [&](const openvdb::Coord* cell) {
        for (size_t i = 0; i < grids.size(); ++i)
        {
            const auto rgb = cell ? accessors[i].getValue(*cell) : grids[i]->background();
            FALCOR_CHECK(std::isfinite(rgb.x()) && std::isfinite(rgb.y()) && std::isfinite(rgb.z()),
                         "Non-finite SDF material coefficient in '{}'.", path);
            v[i] = float3(rgb.x(), rgb.y(), rgb.z());
        }
        auto slopes = [&](uint32_t i, int ch) { return float4(v[i+2][ch], v[i+3][ch], v[i+4][ch], v[i+5][ch]); };
        records.insert(records.end(), {float4(v[0], 0.f), float4(v[1], 0.f), slopes(0, 0), slopes(0, 1), slopes(0, 2)});
        for (uint32_t i = 6; i < colorGrids; ++i) records.emplace_back(v[i], 0.f);
        if (hasPBR())
        {
            const uint32_t i = colorGrids;
            records.emplace_back(v[i].x, v[i].y, v[i+1].x, v[i+1].y);
            records.push_back(slopes(i, 0));
            records.push_back(slopes(i, 1));
            if (xyz)
            {
                records.emplace_back(v[i+6].x, v[i+6].y, v[i+7].x, v[i+7].y);
                records.emplace_back(v[i+8], 0.f);
            }
            else if (mLayerAxis >= 0)
                records.emplace_back(v[i+6], 0.f);
        }
        if (hasNoise())
        {
            // The last column stores L33,L43,L44 in the spare components of the first three rows.
            const auto tail = hasPBR() ? v[noiseGrid+4] : float3(0.f);
            records.emplace_back(v[noiseGrid], tail.x);
            records.emplace_back(v[noiseGrid+1], tail.y);
            if (hasPBR())
            {
                records.emplace_back(v[noiseGrid+2], tail.z);
                records.emplace_back(v[noiseGrid+3], 0.f);
            }
        }
    };
    pack(nullptr);
    for (auto it = area->cbeginValueOn(); it; ++it)
    {
        const auto active = it.getBoundingBox();
        for (auto vox = active.begin(); vox; ++vox)
        {
            const auto cell = *vox;
            const uint32_t x = cell.x(), y = cell.y(), z = cell.z();
            uint32_t slot = ((x * 73856093u) ^ (y * 19349663u) ^ (z * 83492791u)) & mHashMask;
            while (entries[slot].w) slot = (slot + 1) & mHashMask;
            entries[slot] = uint4(x, y, z, uint32_t(records.size()));
            pack(&cell);
        }
    }
    file.close();
    mpEntries = device->createStructuredBuffer(sizeof(uint4), tableSize, ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, entries.data());
    mpRecords = device->createStructuredBuffer(sizeof(float4), uint32_t(records.size()), ResourceBindFlags::ShaderResource,
                                               MemoryType::DeviceLocal, records.data());
}

void SdfField::Material::bind(const ShaderVar& var, bool enableNoise, bool enableMaps) const
{
    var["entries"] = mpEntries;
    var["records"] = mpRecords;
    var["hashMask"] = mHashMask;
    var["resolution"] = mResolution;
    var["layerAxis"] = mLayerAxis;
    var["noiseOffset"] = enableNoise ? mNoiseOffset : 0u;
    var["pbrOffset"] = enableMaps ? mPbrOffset : 0u;
}
