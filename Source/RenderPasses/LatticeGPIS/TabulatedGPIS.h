#pragma once
#include "Falcor.h"
#include "TabulatedGPISFormat.h"

/** One or two independent trilinear GP fields in world space. */
class TabulatedGPIS
{
public:
    TabulatedGPIS(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path);
    Falcor::AABB bounds() const { return mBounds; }
    void bind(const Falcor::ShaderVar& field) const;
    void prepareOctree(Falcor::ref<Falcor::Device> device, float band);
    Falcor::ref<Falcor::Buffer> buildMacroMajorants(Falcor::ref<Falcor::Device> device) const;
    uint32_t octreeNodeCount() const { return mpNodes ? mpNodes->getElementCount() : 0; }
    void validateLattice(float spacingInEll, float radiusInEll, bool twoLevel, Falcor::float2 baseEll) const;

private:
    struct Object
    {
        TabulatedFormat::ObjectHeader header = {};
        float validCells[3] = {};
        Falcor::ref<Falcor::Texture> mean, sigma, ell;
    };

    TabulatedFormat::FileHeader mHeader;
    Object mObjects[2];
    Falcor::AABB mBounds;
    float mMaxEll = 0.f;
    float mOctreeBand = 0.f;
    Falcor::int4 mTiles[2] = {};
    Falcor::ref<Falcor::Buffer> mpNodes, mpEntries;
};
