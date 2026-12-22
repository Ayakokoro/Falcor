#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "SdfField.h"

using namespace Falcor;

/** Volume path tracing of a tabulated GPIS or a filtered isotropic mesh GPIS. */
class MacrofacetGPISPass : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(MacrofacetGPISPass, "MacrofacetGPISPass", "Trace a macrofacet medium derived from GPIS statistics.");

    static ref<MacrofacetGPISPass> create(ref<Device> device, const Properties& props)
    {
        return make_ref<MacrofacetGPISPass>(device, props);
    }

    MacrofacetGPISPass(ref<Device> device, const Properties& props) : RenderPass(device) { setProperties(props); }
    Properties getProperties() const override;
    void setProperties(const Properties& props) override;
    RenderPassReflection reflect(const CompileData&) override;
    void compile(RenderContext*, const CompileData&) override { mReset = true; }
    void onHotReload(HotReloadFlags) override { mReset = true; }
    void setScene(RenderContext*, const ref<Scene>& scene) override;
    void execute(RenderContext* context, const RenderData& data) override;
    void renderUI(Gui::Widgets& widget) override;

private:
    struct Options
    {
        std::filesystem::path sdfFile;
        std::string phase = "conductor";
        float3 sdfFixedAlbedo = float3(-1.f);
        bool sdfFrostbiteDiffuse = false;
        float sdfRoughness = .5f;
        float sdfMetallic = 0.f;
        std::string tracking = "integral";
        uint32_t vdbStepsPerCell = 16;
        bool shaderballReference = false;
        bool tabulatedOctree = true;
        uint32_t tabulatedOctreeLeafSize = 4;
        float tabulatedOctreeSigma = 3.f;
        bool sdfSunEnabled = false;
        float3 sdfSunDirection = float3(-.90f, .36f, .24f);
        float3 sdfProbeDirection = float3(0.f, 1.f, 0.f);
        float3 sdfSunIrradiance = float3(6.8f, 6.1f, 5.f);
        float sdfSunSkyScale = .22f;
        bool sdfUseSceneEnvMap = false;
        bool sdfGroundEnabled = false;
        float3 sdfGroundAlbedo = float3(.33f, .305f, .255f);
        float sdfGroundHalfExtent = 600.f;
        bool sdfPrimaryAlbedo = false;
        bool sdfPrimaryNormals = false;
        uint32_t weaveMode = 2;
        bool weaveDual = true;
        uint32_t jointMaterialMode = 1;
        bool jointClipToBounds = false;
        bool sdfPrimaryDistance = false;
        bool sdfDirectOnly = false;
        bool useRussianRoulette = true;
        uint32_t russianRouletteStartBounce = 3;
        uint32_t maxBounces = 20;
        uint32_t seed = 0;

        template<typename Archive>
        void serialize(Archive& ar)
        {
            ar("sdfFile", sdfFile);
            ar("phase", phase);
            ar("sdfFixedAlbedo", sdfFixedAlbedo);
            ar("sdfFrostbiteDiffuse", sdfFrostbiteDiffuse);
            ar("sdfRoughness", sdfRoughness);
            ar("sdfMetallic", sdfMetallic);
            ar("tracking", tracking);
            ar("vdbStepsPerCell", vdbStepsPerCell);
            ar("shaderballReference", shaderballReference);
            ar("tabulatedOctree", tabulatedOctree);
            ar("tabulatedOctreeLeafSize", tabulatedOctreeLeafSize);
            ar("tabulatedOctreeSigma", tabulatedOctreeSigma);
            ar("sdfSunEnabled", sdfSunEnabled);
            ar("sdfSunDirection", sdfSunDirection);
            ar("sdfProbeDirection", sdfProbeDirection);
            ar("sdfSunIrradiance", sdfSunIrradiance);
            ar("sdfSunSkyScale", sdfSunSkyScale);
            ar("sdfUseSceneEnvMap", sdfUseSceneEnvMap);
            ar("sdfGroundEnabled", sdfGroundEnabled);
            ar("sdfGroundAlbedo", sdfGroundAlbedo);
            ar("sdfGroundHalfExtent", sdfGroundHalfExtent);
            ar("sdfPrimaryAlbedo", sdfPrimaryAlbedo);
            ar("sdfPrimaryNormals", sdfPrimaryNormals);
            ar("weaveMode", weaveMode);
            ar("weaveDual", weaveDual);
            ar("jointMaterialMode", jointMaterialMode);
            ar("jointClipToBounds", jointClipToBounds);
            ar("sdfPrimaryDistance", sdfPrimaryDistance);
            ar("sdfDirectOnly", sdfDirectOnly);
            ar("useRussianRoulette", useRussianRoulette);
            ar("russianRouletteStartBounce", russianRouletteStartBounce);
            ar("maxBounces", maxBounces);
            ar("seed", seed);
        }
    };

    void applyOptions(Options options, bool reload);
    Options mOptions;
    std::unique_ptr<SdfField> mpField;
    ref<Buffer> mpMajorants;
    ref<ComputePass> mpTrace;
    ref<Scene> mpScene;
    bool mUseEnvMap = false, mWriteCoverage = false, mWriteFirstHit = false, mDelta = false, mReset = true;
    bool mWriteVisibilityPair = false;
    uint32_t mFrameIndex = 0;
    std::string mError;
};
