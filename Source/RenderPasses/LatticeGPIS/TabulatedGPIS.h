#pragma once
#include "Falcor.h"
#include "TabulatedGPISFormat.h"
#include <vector>

/** One or two independent trilinear GP fields in world space. */
class TabulatedGPIS
{
public:
    TabulatedGPIS(Falcor::ref<Falcor::Device> device, const std::filesystem::path& path);
    Falcor::AABB bounds() const { return mBounds; }
    uint32_t objectCount() const { return mHeader.objectCount; }
    const TabulatedFormat::ObjectHeader& header(uint32_t id) const { return mObjects[id].header; }
    Falcor::float3 validCells(uint32_t id) const
    {
        const auto& v = mObjects[id].validCells;
        return Falcor::float3(v[0], v[1], v[2]);
    }
    void bind(const Falcor::ShaderVar& field) const;
    void prepareOctree(Falcor::ref<Falcor::Device> device, float band, uint32_t leafSize);
    void prepareNodeBounds(Falcor::ref<Falcor::Device> device, float spacingInEll, float radiusInEll);
    void bindNodeBounds(const Falcor::ShaderVar& root) const;
    Falcor::ref<Falcor::Buffer> buildAdaptiveKernels(Falcor::ref<Falcor::Device> device, float spacingInEll, float radiusInEll) const;
    Falcor::ref<Falcor::Buffer> buildMacroMajorants(Falcor::ref<Falcor::Device> device, bool pointwise = false) const;
    uint32_t octreeNodeCount() const
    {
        const auto& nodes = mOctrees[mActiveOctree].nodes;
        return nodes ? nodes->getElementCount() : 0;
    }
    bool hasLinearProfiles() const { return mLinearProfiles; }
    bool hasWeave() const { return bool(mpWeaveAtlas); }
    bool hasJointGrid() const { return bool(mpJointPages); }
    void bindJoint(const Falcor::ShaderVar& root, uint32_t materialMode) const;
    void bindJointSpacing(const Falcor::ShaderVar& root, bool directional) const;
    bool editJoint(Falcor::Gui::Widgets& w, uint32_t& materialMode) const;
    float octreeBandLimit() const { return hasJointGrid() ? mJoint.band : 32.f; }
    void bindWeave(const Falcor::ShaderVar& root, uint32_t mode, bool dual) const;
    static bool editWeave(Falcor::Gui::Widgets& w, uint32_t& mode, bool& dual);
    // Constant or one-axis length profiles only. Test the steepest segment
    // across all objects, including joins between compressed slabs.
    bool supportsKnotCache(float stepInMinEll) const
    {
        return stepInMinEll <= 0.5f && mMaxEllSlope * stepInMinEll <= 0.25f;
    }
    void validateLattice(float spacingInEll, float radiusInEll, bool twoLevel, Falcor::float2 baseEll, uint32_t subdivisions = 1) const;

private:
    struct Object
    {
        TabulatedFormat::ObjectHeader header = {};
        float validCells[3] = {};
        bool mayHaveConstantEll = true;
        Falcor::ref<Falcor::Texture> mean, sigma, ell;
    };

    TabulatedFormat::FileHeader mHeader;
    TabulatedFormat::WeaveHeader mWeave = {};
    TabulatedFormat::JointHeader mJoint = {};
    Falcor::float4 mJointMaxQ[3] = {}; // Componentwise maxima of the absolute precision entries.
    Falcor::ref<Falcor::Buffer> mpJointPages, mpJointGeometry, mpJointMaterial;
    void bindJointGeometry(const Falcor::ShaderVar& root) const;
    Falcor::ref<Falcor::Texture> mpWeaveAtlas;
    Object mObjects[2];
    Falcor::AABB mBounds;
    float mMaxEll = 0.f;
    float mMaxEllSlope = 0.f;
    bool mLinearProfiles = true;
    bool mPositiveSigma = true;
    // Each resolution is built lazily. Changing leaf size in the viewer
    // should not re-read and reclassify the entire field on every toggle.
    struct Octree
    {
        float band = 0.f;
        Falcor::int4 tiles[2] = {};
        Falcor::ref<Falcor::Buffer> nodes, entries;
        // Only active 16^3 entries, including collapsed in-band regions,
        // need the finer 8^3 statistical bounds.
        std::vector<uint32_t> activeEntries;
        Falcor::ref<Falcor::Buffer> boundMap, bounds;
        float spacingInEll = 0.f, radiusInEll = 0.f;
    };
    Octree mOctrees[2];
    uint32_t mActiveOctree = 0;
};
