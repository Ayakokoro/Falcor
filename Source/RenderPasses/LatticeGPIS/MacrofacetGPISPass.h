#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "TabulatedGPIS.h"

using namespace Falcor;

/** Volume path tracing of the local statistics in a tabulated GPIS. */
class MacrofacetGPISPass : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(MacrofacetGPISPass, "MacrofacetGPISPass", "Trace a macrofacet medium derived from a tabulated GPIS.");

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
        std::string tracking = "integral";
        bool shaderballReference = false;
        bool tabulatedOctree = true;
        float tabulatedOctreeSigma = 3.f;
        bool sdfSunEnabled = false;
        float3 sdfSunDirection = float3(-.90f, .36f, .24f);
        float3 sdfSunIrradiance = float3(6.8f, 6.1f, 5.f);
        float sdfSunSkyScale = .22f;
        bool sdfUseSceneEnvMap = false;
        bool sdfGroundEnabled = false;
        float3 sdfGroundAlbedo = float3(.33f, .305f, .255f);
        float sdfGroundHalfExtent = 600.f;
        bool sdfPrimaryAlbedo = false;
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
            ar("tracking", tracking);
            ar("shaderballReference", shaderballReference);
            ar("tabulatedOctree", tabulatedOctree);
            ar("tabulatedOctreeSigma", tabulatedOctreeSigma);
            ar("sdfSunEnabled", sdfSunEnabled);
            ar("sdfSunDirection", sdfSunDirection);
            ar("sdfSunIrradiance", sdfSunIrradiance);
            ar("sdfSunSkyScale", sdfSunSkyScale);
            ar("sdfUseSceneEnvMap", sdfUseSceneEnvMap);
            ar("sdfGroundEnabled", sdfGroundEnabled);
            ar("sdfGroundAlbedo", sdfGroundAlbedo);
            ar("sdfGroundHalfExtent", sdfGroundHalfExtent);
            ar("sdfPrimaryAlbedo", sdfPrimaryAlbedo);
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
    std::unique_ptr<TabulatedGPIS> mpField;
    ref<Buffer> mpMajorants;
    ref<ComputePass> mpTrace;
    ref<Scene> mpScene;
    bool mUseEnvMap = false, mWriteCoverage = false, mDelta = false, mReset = true;
    uint32_t mFrameIndex = 0;
    std::string mError;
};
