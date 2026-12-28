#pragma once
#include "Falcor.h"
#include "Core/Pass/ComputePass.h"
#include "RenderGraph/RenderPass.h"
#include "Rendering/Lights/EnvMapSampler.h"
#include "DensityClipmap.h"
#include "MeshClipmap.h"
#include "MeshDistanceField.h"
#include "MountainGPISVolume.h"
#include "SdfField.h"
#include "UnifiedGPISField.h"

using namespace Falcor;

class LatticeGPISPass : public RenderPass
{
public:
    FALCOR_PLUGIN_CLASS(LatticeGPISPass, "LatticeGPISPass", "Render a Gaussian process implicit surface over a signed distance field.");

    static ref<LatticeGPISPass> create(ref<Device> device, const Properties& props) { return make_ref<LatticeGPISPass>(device, props); }
    LatticeGPISPass(ref<Device> device, const Properties& props);
    void setProperties(const Properties& props) override;
    Properties getProperties() const override;
    RenderPassReflection reflect(const CompileData& compileData) override;
    void compile(RenderContext* context, const CompileData& compileData) override;
    void onHotReload(HotReloadFlags) override { mReset = true; }
    void execute(RenderContext* context, const RenderData& renderData) override;
    void setScene(RenderContext* context, const ref<Scene>& scene) override;
    bool onMouseEvent(const MouseEvent& event) override;
    bool onKeyEvent(const KeyboardEvent& event) override;
    void renderUI(Gui::Widgets& widget) override;

    enum class KernelMode : uint32_t
    {
        Stationary,
        Linear,
        Spatial
    };
    FALCOR_ENUM_INFO(KernelMode, {{KernelMode::Stationary, "stationary"}, {KernelMode::Linear, "linear"}, {KernelMode::Spatial, "spatial"}});
    enum class SdfBSDF : uint32_t { Auto, Lambert, GGX, GGXFixed };
    FALCOR_ENUM_INFO(SdfBSDF, {{SdfBSDF::Auto, "auto"}, {SdfBSDF::Lambert, "lambert"},
                              {SdfBSDF::GGX, "ggx"}, {SdfBSDF::GGXFixed, "ggxFixed"}});
    enum class SdfMaterialMode : uint32_t { Auto, Legacy, Mean, Coupled, Stochastic };
    FALCOR_ENUM_INFO(SdfMaterialMode, {{SdfMaterialMode::Auto, "auto"}, {SdfMaterialMode::Legacy, "legacy"},
                                      {SdfMaterialMode::Mean, "mean"}, {SdfMaterialMode::Coupled, "coupled"},
                                      {SdfMaterialMode::Stochastic, "stochastic"}});
    enum class SdfLOD : uint32_t { Auto, Fine, MeanOnly, Filtered };
    FALCOR_ENUM_INFO(SdfLOD, {{SdfLOD::Auto, "auto"}, {SdfLOD::Fine, "fine"}, {SdfLOD::MeanOnly, "meanOnly"}, {SdfLOD::Filtered, "filtered"}});

private:
    struct Options
    {
        std::filesystem::path sdfFile;
        SdfLOD sdfLOD = SdfLOD::Auto;
        bool sdfDirectionalKernel = true;
        // 0 original, 1 conditional mean, 2 empirical Gaussian, 3 projected axes, 4 axes,
        // 5 centered original Gaussian, 6 empirical Gaussian with original drift,
        // 7 projected axes for shading only (preserves the GP birth gradient).
        uint32_t sdfTransverseMode = 0;
        std::filesystem::path sdfTransverseFile;
        std::filesystem::path sdfLocalRateFile; // Optional canopy free-flight control, with mode 7.
        bool multiscaleACF = true; // Use the fitted two-scale kernel when available on the filtered SDF level.
        bool sdfSkyLighting = false;
        bool sdfSunEnabled = false;
        bool shaderballReference = false; // Shared quad, environment and mirror for tabulated comparisons.
        bool useMirrorNEE = false; // Guide the transverse GPIS gradient using the square emitter.
        float shaderballSize = 5.f; // Side length at fixed radiant power.
        float shaderballEnvScale = 1.f;
        bool sunriseSky = false; // Camera sky and aerial perspective for the textured spatial clipmap.
        float3 sdfSunDirection = float3(-.90f, .36f, .24f); // World direction from the hit towards the light.
        float3 sdfProbeDirection = float3(0.f, 1.f, 0.f); // Second shadow probe, only used by the paired visibility outputs.
        float3 sdfSunIrradiance = float3(6.8f, 6.1f, 5.f);
        float sdfSunSkyScale = .22f;
        bool sdfUseSceneEnvMap = false;
        bool useNEE = true, useMIS = true, importanceSampleEnv = true;
        bool sdfGroundEnabled = false;
        float3 sdfGroundAlbedo = float3(.33f, .305f, .255f);
        float sdfGroundHalfExtent = 600.f; // Square centered at world origin on y = 0.
        SdfMaterialMode sdfMaterialMode = SdfMaterialMode::Auto;
        SdfBSDF sdfBSDF = SdfBSDF::Auto;
        float3 sdfFixedAlbedo = float3(-1.f);
        bool sdfFrostbiteDiffuse = false;
        float sdfRoughness = .5f, sdfMetallic = 0.f;
        bool sdfPrimaryRM = false;
        bool sdfDirectOnly = false;
        bool sdfPrimaryAlbedo = false;
        bool sdfPrimaryDistance = false;
        bool sdfPrimaryNormals = false; // Unit world normal in RGB and world hit distance in A.
        std::filesystem::path meshFile;
        std::filesystem::path mountainGPISFile;
        MountainLOD mountainLOD = MountainLOD::Fine;
        bool mountainPrimaryNormals = false;
        std::filesystem::path cloudLODFile;
        CloudLOD cloudLOD = CloudLOD::Directional;
        std::filesystem::path baseColorTexture;
        uint32_t clipmapResolution = 33;
        uint32_t clipmapLevels = 8;
        float clipmapUpdateBudgetMs = 2.f;
        std::string gridName = "sdf";
        KernelMode kernelMode = KernelMode::Stationary;
        float correlationLength = 0.2f;
        float amplitude = 0.02f;
        float correlationLengthEnd = 0.032f;
        float amplitudeEnd = 0.0016f;
        float2 heightRange = {0.f, 0.6f};
        float latticeSpacingInEll = 0.5f;
        uint32_t cloudPairSpacing = 2; // .cloudpair only: shared, independent, independent with long-knot cache.
        uint32_t latticeMode = 0; // Tabulated fields: 0 varying, 1 two-level, 2 gradient-matched two-level.
        uint32_t weaveMode = 2;
        bool weaveDual = true;
        uint32_t jointMaterialMode = 1; // 0 area mean, 1 joint, 2 joint with RGB residuals.
        bool jointRaySpacing = false; // Bound the shortest correlation length along the current ray.
        bool jointClipToBounds = false; // Expose solid portions of a cut specimen at the box entry.
        float2 latticeBaseEll = float2(0.f); // Per object, zero selects the field's minimum length.
        uint32_t latticePairCapacity = 16; // Gaussian pairs per ray in the unified field shader.
        uint32_t latticeKnotSubdivisions = 0; // 1 or 2 reuses noise jets across voxels, 0 evaluates every face.
        uint32_t latticeAdaptiveSteps = 0; // Maximum number of whole fine intervals tested together (0, 2 or 4).
        float latticeNodeSigma = 0.f; // Cross-cell increment margin in standard deviations. Zero disables node jumps.
        bool sdfShadowAnyHit = false; // Stop at the first certified occlusion on a directional-light ray.
        float kernelRadiusInEll = 3.f;
        float fieldBlendWidth = 0.04f;
        float fieldBandSigma = 0.f;
        bool tabulatedOctree = true;
        uint32_t tabulatedOctreeLeafSize = 1;
        float tabulatedOctreeSigma = 3.f;
        bool randomLatticePhase = false; // Shift the one-dimensional lattice once per spatial clipmap flight.
        bool densityFirst = false;
        bool cloudStationaryLUT = false; // Spatial clipmap: stationary first-passage fit instead of the local entry rate.
        bool refineDensityRoots = false;
        bool visualizeClipmap = false;
        bool surfaceEnabled = true;
        bool cloudEnabled = false;
        float3 cloudCenter = {0.55f, 0.15f, 0.25f};
        float3 cloudRadii = {1.2f, 0.65f, 0.85f};
        float cloudCorrelationLength = 0.14f;
        float cloudAmplitude = 0.095f;
        float cloudMeanOffset = 0.095f;
        float3 cloudColor = {0.96f, 0.97f, 0.99f};
        std::filesystem::path cloudDensityFile;
        std::string cloudDensityGrid = "density";
        bool densityUseClipmap = true;
        uint32_t densityClipmapResolution = 65;
        uint32_t densityClipmapLevels = 8;
        float cloudExtinctionScale = 1.f;
        float cloudDensityWorldScale = 1.f;
        float3 cloudDensityTranslation = float3(0.f);
        bool useRussianRoulette = false;
        uint32_t russianRouletteStartBounce = 3;
        uint32_t seed = 0;
        bool usesTabulatedNodeBounds() const { return tabulatedOctree && latticeNodeSigma > 0.f && !latticeMode && !latticeKnotSubdivisions; }
        bool usesClipNodeBounds() const
        {
            return latticeNodeSigma > 0.f && usesUnifiedField() && !usesFixedVolume() && !showsClipmapVoxels() && activeBandSigma() > 0.f;
        }
        bool usesBakedMountain() const { return !mountainGPISFile.empty(); }
        bool usesBakedCloud() const { return !cloudLODFile.empty(); }
        bool usesFixedVolume() const { return usesBakedMountain() || usesBakedCloud(); }
        bool usesUnifiedField() const { return usesFixedVolume() || (sdfFile.empty() && kernelMode == KernelMode::Spatial); }
        bool showsClipmapVoxels() const { return !usesFixedVolume() && usesUnifiedField() && visualizeClipmap; }
        bool decodesDensity() const { return densityFirst && usesUnifiedField() && !usesFixedVolume() && !visualizeClipmap; }
        float activeBandSigma() const { return decodesDensity() ? 0.f : fieldBandSigma; }
        bool usesDualFieldShader() const { return !usesUnifiedField() && (cloudEnabled || !surfaceEnabled); }
        bool usesDensityShader() const { return !usesUnifiedField() && cloudEnabled && !cloudDensityFile.empty(); }
        UnifiedGPISParameters unifiedParameters() const;
        bool hasVaryingKernel() const
        {
            return kernelMode == KernelMode::Linear && (correlationLength != correlationLengthEnd || amplitude != amplitudeEnd);
        }
        AABB cloudBounds(const DensityClipmap* density) const;
        void validate(const AABB& bounds, const DensityClipmap* density, bool bakedSdf) const;
    };

    void setOptions(Options options, const Properties& props);
    void renderDensitySourceUI(Gui::Widgets& widget);
    void updateStationaryWeights(const Options& options);
    AABB getFieldBounds() const;
    void frameField();
    Options mOptions;
    std::unique_ptr<SdfField> mpField;
    const MountainGPISVolume* mpSdfLevel = nullptr; // Resident levels are owned by mpField.
    bool mCoarseSdf = false;
    std::shared_ptr<SdfField::Material> mpSdfMaterial;
    std::shared_ptr<const MeshDistanceField> mpMesh;
    MeshDistanceField::SurfaceUVBuffers mSurfaceUV;
    ref<Texture> mpBaseColor;
    ref<Sampler> mpMeshSampler;
    std::unique_ptr<MeshClipmap> mpClipmap;
    std::unique_ptr<MountainGPISVolume> mpFixedVolume;
    std::unique_ptr<DensityClipmap> mpDensityClipmap;
    ref<ComputePass> mpTrace;
    ref<ComputePass> mpStatistics;
    float3 mStatEye = {}, mStatU = {}, mStatV = {}, mStatW = {};
    bool mUsingSceneEnvMap = false;
    bool mUsingNEE = false;
    std::unique_ptr<EnvMapSampler> mpEnvironment;
    ref<Buffer> mpStationaryWeights;
    ref<Buffer> mpAdaptiveKernels;
    ref<Buffer> mpTransverseLookup, mpTransverseAxes;
    ref<Buffer> mpLocalLookup, mpLocalRates;
    uint32_t mLocalChannels = 0;
    uint32_t mActiveKnotSubdivisions = 0;
    ref<Buffer> mpDensityMeanTable;
    float mStationarySpacingInEll = 0.f;
    int32_t mStationaryRadius = 0;
    float2 mStationaryInvVariance = float2(0.f);
    ref<Scene> mpScene;
    ref<Camera> mpCamera = Camera::create();
    FirstPersonCameraController mController{mpCamera};
    uint32_t mFrameIndex = 0;
    bool mReset = true;
    float3 mSpeedSamplePosition = float3(0.f);
    std::string mFileInput, mGridInput, mTextureInput, mError;
    std::string mDensityFileInput, mDensityGridInput;
};

FALCOR_ENUM_REGISTER(LatticeGPISPass::KernelMode);
FALCOR_ENUM_REGISTER(LatticeGPISPass::SdfMaterialMode);
FALCOR_ENUM_REGISTER(LatticeGPISPass::SdfBSDF);
FALCOR_ENUM_REGISTER(LatticeGPISPass::SdfLOD);
