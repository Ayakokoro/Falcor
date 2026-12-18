#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"

using namespace Falcor;

/** View-dependent colour on the analytical mean slab of the lenticular weave. */
class FlatWeavePass : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(FlatWeavePass, "FlatWeavePass", "Render two prints on the flat weave using a fitted angular response.");

    static ref<FlatWeavePass> create(ref<Device> device, const Properties& props)
    {
        return make_ref<FlatWeavePass>(device, props);
    }

    FlatWeavePass(ref<Device> device, const Properties& props) : RenderPass(device) { setProperties(props); }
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
        std::filesystem::path atlasFile;
        float beta = 1.f;
        uint32_t seed = 0;
        bool sdfPrimaryAlbedo = true;
        bool sdfPrimaryDistance = false;
        bool sdfSunEnabled = false;
        float3 sdfSunDirection = float3(0.f, 1.f, 0.f);
        float3 sdfSunIrradiance = float3(4.f);

        template<typename Archive>
        void serialize(Archive& ar)
        {
            ar("atlasFile", atlasFile);
            ar("beta", beta);
            ar("seed", seed);
            ar("sdfPrimaryAlbedo", sdfPrimaryAlbedo);
            ar("sdfPrimaryDistance", sdfPrimaryDistance);
            ar("sdfSunEnabled", sdfSunEnabled);
            ar("sdfSunDirection", sdfSunDirection);
            ar("sdfSunIrradiance", sdfSunIrradiance);
        }
    };

    void applyOptions(Options options, bool reload);
    Options mOptions;
    ref<Texture> mpAtlas;
    ref<ComputePass> mpPass;
    ref<Scene> mpScene;
    uint32_t mFrameIndex = 0;
    bool mReset = true;
    std::string mError;
};
