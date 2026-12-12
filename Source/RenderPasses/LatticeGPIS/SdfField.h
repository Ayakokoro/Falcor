#pragma once
#include "Falcor.h"
#include "MountainGPISVolume.h"
#include "TabulatedGPIS.h"

/** A scalar SDF sampled at grid nodes. An empty path selects the Tungsten shaderball. */
class SdfField
{
public:
    SdfField(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, const std::string& gridName, bool coarse);
    void bind(const Falcor::ShaderVar& var) const;
    Falcor::AABB getBounds() const { return mBounds; }
    bool hasMaterial() const { return mHasMaterial; }
    TabulatedGPIS* tabulated() { return mpTabulated.get(); }
    const TabulatedGPIS* tabulated() const { return mpTabulated.get(); }
    bool hasLevels() const { return mCoarseSpacing > 0.f; }
    float coarseSpacing() const { return mCoarseSpacing; }
    const MountainGPISVolume* level(Falcor::ref<Falcor::Device> device, bool coarse);

    /** Sparse cell-centered material attached to the node-centered SDF. */
    class Material
    {
    public:
        Material(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path, Falcor::int3 indexMax, bool coarse);
        bool hasNoise() const { return mNoiseOffset != 0; }
        bool hasPBR() const { return mPbrOffset != 0; }
        void bind(const Falcor::ShaderVar& var, bool enableNoise, bool enableMaps) const;

    private:
        Falcor::ref<Falcor::Buffer> mpEntries, mpRecords;
        uint32_t mHashMask;
        uint32_t mNoiseOffset = 0; // float4 offset from the start of a material record.
        uint32_t mPbrOffset = 0;
        int32_t mResolution, mLayerAxis;
    };
    std::shared_ptr<Material> material(Falcor::ref<Falcor::Device> device, bool coarse);

private:
    bool mHasMaterial = false;
    std::unique_ptr<TabulatedGPIS> mpTabulated;
    float mCoarseSpacing = 0.f;
    std::filesystem::path mPath;
    std::unique_ptr<MountainGPISVolume> mLevels[2];
    std::shared_ptr<Material> mMaterials[2];
    Falcor::ref<Falcor::Texture> mpValues;
    Falcor::AABB mBounds;
    Falcor::float3 mWorldOrigin;
    Falcor::float4x4 mWorldToIndex;
    Falcor::int3 mIndexMax;
};
