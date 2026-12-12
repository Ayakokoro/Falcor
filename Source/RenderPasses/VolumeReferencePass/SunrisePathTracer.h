#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "../LatticeGPIS/DensityClipmap.h"
#include "../LatticeGPIS/MeshClipmap.h"
#include "../LatticeGPIS/MeshDistanceField.h"

using namespace Falcor;

// Path-space reference for the sunrise experiment. No GPIS data is sampled.
class SunrisePathTracer : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(SunrisePathTracer, "SunrisePathTracer", "Path trace textured triangles and an isotropically scattering VDB.");
    static ref<SunrisePathTracer> create(ref<Device> device, const Properties& props) { return make_ref<SunrisePathTracer>(device, props); }
    SunrisePathTracer(ref<Device> device, const Properties& props);
    Properties getProperties() const override { return mProperties; }
    RenderPassReflection reflect(const CompileData&) override;
    void setScene(RenderContext*, const ref<Scene>& scene) override { mpScene = scene; mFrameIndex = 0; }
    void execute(RenderContext* context, const RenderData& data) override;

private:
    Properties mProperties;
    std::unique_ptr<DensityClipmap> mpNativeDensity;
    std::unique_ptr<MeshClipmap> mpCloudDensityClipmap;
    MeshDistanceField::SurfaceUVBuffers mMesh;
    ref<Texture> mpAlbedo;
    ref<Sampler> mpSampler;
    ref<ComputePass> mpTrace;
    ref<Scene> mpScene;
    uint32_t mFrameIndex = 0;
    float mFogDistance;
};
