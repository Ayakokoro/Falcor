#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "Rendering/Lights/EnvMapSampler.h"
#include "ReCacheLayout.h"
#include "FCCField.h"
#include "FCCWavefront.h"
#include "TabulatedGPIS.h"

using namespace Falcor;

/** Cached or directly evaluated Global GPIS. Outputs one linear HDR sample per pixel. */
class ReCacheGPISPass : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(ReCacheGPISPass, "ReCacheGPISPass", "Trace Global GPIS with ReCache, March3D or FCC box splines.");
    static ref<ReCacheGPISPass> create(ref<Device> device, const Properties& props)
    {
        return make_ref<ReCacheGPISPass>(device, props);
    }

    ReCacheGPISPass(ref<Device> device, const Properties& props);
    Properties getProperties() const override { return serializeToProperties(mOptions); }
    void setProperties(const Properties& props) override;
    RenderPassReflection reflect(const CompileData&) override;
    void compile(RenderContext*, const CompileData&) override { mReset = true; }
    void onHotReload(HotReloadFlags) override { invalidateLayout(); }
    void setScene(RenderContext*, const ref<Scene>& scene) override { mpScene = scene; mReset = true; }
    void execute(RenderContext* context, const RenderData& data) override;
    void renderUI(Gui::Widgets& widget) override;

private:
    struct Options
    {
        std::filesystem::path sdfFile;
        float kappa = 2.f, band = 3.f;
        uint32_t maxScatters = 2, seed = 0;
        bool skipEmpty = true, freezeRealization = false;
        bool voxelSlope = true;
        std::string fccMode = "off", fccFilter = "gaussian";
        bool fccSparse = false;
        bool fccRealizationCull = true, fccAdaptive = true;
        bool fccPieceCache = true, fccHierarchy = true, fccPieceBounds = true;
        bool fccWavefront = false;
        uint32_t fccTileSize = 16;
        bool march3D = false, marchShared = false;
        bool sampleMeanFaces = false, cellMeanGradient = false;
        float marchStepInEll = .125f;
        bool sdfSunEnabled = false, sdfSkyLighting = true, sdfUseSceneEnvMap = true;
        std::string sdfBSDF = "ggx";
        float3 quadCenter = float3(0.f, 5.f, 0.f);
        float quadSize = 0.f;
        float3 quadPower = float3(300.f);
        float3 sdfSunDirection = float3(0.f, 1.f, 0.f);
        float3 sdfSunIrradiance = float3(4.51f);
        float sdfSunSkyScale = 1.f;
        bool sdfGroundEnabled = false;
        float3 sdfGroundAlbedo = float3(.2f);
        float sdfGroundHalfExtent = 10.f;
        bool sdfPrimaryAlbedo = false, sdfPrimaryDistance = false, sdfPrimaryNormals = false;
        bool useNEE = true, useMIS = true, importanceSampleEnv = false;
        // Controlled comparison with Lattice's tilted emitter and ideal mirror.
        bool shaderballReference = false;
        float shaderballSize = 5.f, shaderballEnvScale = 1.f;
        FCCSparseOptions sparseOptions() const
        {
            return {fccSparse ? fccTileSize : 0u, band, fccRealizationCull, fccAdaptive, fccHierarchy, fccPieceCache, fccPieceBounds};
        }
        template<typename Archive>
        void serialize(Archive& ar)
        {
            ar("sdfFile", sdfFile);
            ar("kappa", kappa);
            ar("band", band);
            ar("maxScatters", maxScatters);
            ar("seed", seed);
            ar("skipEmpty", skipEmpty);
            ar("voxelSlope", voxelSlope);
            ar("fccMode", fccMode);
            ar("fccFilter", fccFilter);
            ar("fccSparse", fccSparse);
            ar("fccRealizationCull", fccRealizationCull);
            ar("fccAdaptive", fccAdaptive);
            ar("fccPieceCache", fccPieceCache);
            ar("fccHierarchy", fccHierarchy);
            ar("fccPieceBounds", fccPieceBounds);
            ar("fccWavefront", fccWavefront);
            ar("fccTileSize", fccTileSize);
            ar("march3D", march3D);
            ar("marchShared", marchShared);
            ar("sampleMeanFaces", sampleMeanFaces);
            ar("cellMeanGradient", cellMeanGradient);
            ar("marchStepInEll", marchStepInEll);
            ar("freezeRealization", freezeRealization);
            ar("sdfSunEnabled", sdfSunEnabled);
            ar("sdfBSDF", sdfBSDF);
            ar("quadCenter", quadCenter);
            ar("quadSize", quadSize);
            ar("quadPower", quadPower);
            ar("sdfSkyLighting", sdfSkyLighting);
            ar("sdfUseSceneEnvMap", sdfUseSceneEnvMap);
            ar("sdfSunDirection", sdfSunDirection);
            ar("sdfSunIrradiance", sdfSunIrradiance);
            ar("sdfSunSkyScale", sdfSunSkyScale);
            ar("sdfGroundEnabled", sdfGroundEnabled);
            ar("sdfGroundAlbedo", sdfGroundAlbedo);
            ar("sdfGroundHalfExtent", sdfGroundHalfExtent);
            ar("sdfPrimaryAlbedo", sdfPrimaryAlbedo);
            ar("sdfPrimaryDistance", sdfPrimaryDistance);
            ar("sdfPrimaryNormals", sdfPrimaryNormals);
            ar("useNEE", useNEE);
            ar("useMIS", useMIS);
            ar("importanceSampleEnv", importanceSampleEnv);
            ar("shaderballReference", shaderballReference);
            ar("shaderballSize", shaderballSize);
            ar("shaderballEnvScale", shaderballEnvScale);
        }
    };
    void invalidateLayout();
    void prepare(RenderContext* context);
    Options mOptions;
    std::unique_ptr<TabulatedGPIS> mpField;
    std::unique_ptr<ReCacheLayout> mpLayout;
    std::unique_ptr<FCCField> mpFCC;
    std::unique_ptr<FCCWavefront> mpWavefront;
    ref<Buffer> mpCorners, mpActiveTiles, mpActiveVoxels;
    ref<Sampler> mpLinear;
    std::unique_ptr<EnvMapSampler> mpEnvironment;
    ref<ComputePass> mpGenerate, mpFlags, mpTrace;
    ref<Scene> mpScene;
    uint32_t mFrame = 0;
    bool mReset = true, mEnv = false;
};
