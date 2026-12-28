#include "LatticeGPISPass.h"
#include "BakedGPISPass.h"
#include "MacrofacetGPISPass.h"
#include "ReCacheGPISPass.h"
#include "FlatWeavePass.h"
#include "MeshSDFBake.h"
#include "MountainGPISBake.h"
#include "Core/AssetResolver.h"
#include "RenderGraph/RenderPassStandardFlags.h"
#include "Scene/Lights/EnvMap.h"
#include "Utils/Image/Bitmap.h"
#include "Utils/Timing/Profiler.h"
#include <fstream>

namespace
{
const float3 kReferenceEye(2.f, 3.f, 7.f);
const float3 kReferenceTarget(0.f, 0.6f, 0.f);
constexpr const char* kStatOutputs[] = {"statDepth0", "statDepth1", "statNormal", "statDiag", "statCross"};

// CEDARTR1 stores sparse XYZ node indices (X fastest) and two unsigned
// unit axes with probabilities. Lookup 0 represents missing observations.
void loadTransverseAxes(const ref<Device>& device, const std::filesystem::path& path, int3 cells,
                        ref<Buffer>& lookup, ref<Buffer>& axes)
{
    struct Header { char magic[8]; uint32_t x, y, z, count; };
    struct Record { uint32_t node; float data[8]; };
    static_assert(sizeof(Header) == 24 && sizeof(Record) == 36);
    std::ifstream file(path, std::ios::binary);
    Header h = {};
    file.read(reinterpret_cast<char*>(&h), sizeof(h));
    FALCOR_CHECK(file && std::string_view(h.magic, 8) == "CEDARTR1" &&
                 h.x == uint32_t(cells.x + 1) && h.y == uint32_t(cells.y + 1) && h.z == uint32_t(cells.z + 1),
                 "Invalid transverse axis file or mismatched grid dimensions in '{}'.", path);
    const uint64_t size = uint64_t(h.x) * h.y * h.z;
    FALCOR_CHECK(size <= UINT32_MAX && h.count && h.count <= size && h.count < UINT32_MAX / 2 &&
                 std::filesystem::file_size(path) == sizeof(Header) + uint64_t(h.count) * sizeof(Record),
                 "Invalid number of transverse records in '{}'.", path);
    std::vector<uint32_t> index(size, 0);
    std::vector<float4> values(2 * (h.count + 1), float4(0.f));
    for (uint32_t i = 1; i <= h.count; ++i)
    {
        Record r;
        file.read(reinterpret_cast<char*>(&r), sizeof(r));
        FALCOR_CHECK(file && r.node < size && !index[r.node], "Invalid or repeated transverse node at record {} in '{}'.", i, path);
        index[r.node] = i;
        for (uint32_t j = 0; j < 2; ++j)
        {
            const float* a = r.data + 4 * j;
            float3 n(a[0], a[1], a[2]);
            FALCOR_CHECK(std::abs(dot(n, n) - 1.f) < .001f && a[3] >= 0.f && a[3] <= 1.f,
                         "Invalid transverse axis at record {} in '{}'.", i, path);
            values[2 * i + j] = float4(n, a[3]);
        }
        FALCOR_CHECK(std::abs(r.data[3] + r.data[7] - 1.f) < .0001f, "Invalid transverse weights at record {} in '{}'.", i, path);
    }
    lookup = device->createStructuredBuffer(sizeof(uint32_t), uint32_t(size), ResourceBindFlags::ShaderResource,
                                            MemoryType::DeviceLocal, index.data());
    axes = device->createStructuredBuffer(sizeof(float4), uint32_t(values.size()), ResourceBindFlags::ShaderResource,
                                          MemoryType::DeviceLocal, values.data());
}

// CEDARLC1. Address 0 is vacuum, UINT32_MAX marks resolved wood.
// The other addresses select one scalar rate or u and six precision entries.
uint32_t loadLocalRates(const ref<Device>& device, const std::filesystem::path& path, int3 cells,
                        ref<Buffer>& lookup, ref<Buffer>& rates)
{
    struct Header { char magic[8]; uint32_t x, y, z, channels, count; };
    static_assert(sizeof(Header) == 28);
    std::ifstream file(path, std::ios::binary);
    Header h = {};
    file.read(reinterpret_cast<char*>(&h), sizeof(h));
    FALCOR_CHECK(file && std::string_view(h.magic, 8) == "CEDARLC1" &&
                 h.x == uint32_t(cells.x + 1) && h.y == uint32_t(cells.y + 1) && h.z == uint32_t(cells.z + 1) &&
                 (h.channels == 1 || h.channels == 7), "Invalid local rate grid '{}'.", path);
    const uint64_t n = uint64_t(h.x) * h.y * h.z;
    const uint64_t m = uint64_t(h.channels) * (uint64_t(h.count) + 1);
    FALCOR_CHECK(n <= UINT32_MAX && h.count && h.count <= n && m <= UINT32_MAX &&
                 std::filesystem::file_size(path) == sizeof(h) + 4 * (n + m), "Invalid local rate file size '{}'.", path);
    std::vector<uint32_t> ids(n);
    std::vector<float> values(m);
    file.read(reinterpret_cast<char*>(ids.data()), 4 * n);
    file.read(reinterpret_cast<char*>(values.data()), 4 * m);
    FALCOR_CHECK(file && std::all_of(ids.begin(), ids.end(), [&](uint32_t i) { return i == UINT32_MAX || i <= h.count; }) &&
                 std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
                 "Invalid local rate data '{}'.", path);
    lookup = device->createStructuredBuffer(4, uint32_t(n), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, ids.data());
    rates = device->createStructuredBuffer(4, uint32_t(m), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, values.data());
    return h.channels;
}
} // namespace

extern "C" FALCOR_API_EXPORT void registerPlugin(PluginRegistry& registry)
{
    registry.registerClass<RenderPass, LatticeGPISPass>();
    registry.registerClass<RenderPass, BakedGPISPass>();
    registry.registerClass<RenderPass, MacrofacetGPISPass>();
    registry.registerClass<RenderPass, ReCacheGPISPass>();
    registry.registerClass<RenderPass, FlatWeavePass>();
    ScriptBindings::registerBinding([](pybind11::module& m) {
        m.def("read_mesh_acf_stats", &MeshSDF::readAcfStats, pybind11::arg("path"),
              "Read the pair-weighted training and held-out lag errors of a multiscale SDF bake.");
        m.def("bake_mesh_sdf", [](const std::filesystem::path& mesh, const std::filesystem::path& output, int resolution,
                                  double padding, bool material, std::optional<int> materialResolution,
                                  std::optional<int> samples, std::optional<std::filesystem::path> albedo, const std::string& axis,
                                  bool fitLod, std::optional<float> fineAmplitude, std::optional<float> fineLength,
                                  std::optional<int> coarseResolution, std::optional<int> coarseMaterialResolution, bool spatialFit,
                                  const std::string& momentFit, bool materialNoise,
                                  std::optional<std::filesystem::path> roughness, std::optional<std::filesystem::path> metallic,
                                  bool multiscaleACF, int acfRangeCells, std::optional<float> acfSplitLimit) {
            MeshSDF::BakeOptions options;
            if (material)
            {
                auto& mat = options.material.emplace();
                mat.resolution = materialResolution;
                mat.samplesPerCell = samples.value_or(mat.samplesPerCell);
                if (albedo) mat.albedo = *albedo;
                mat.layerAxis = axis;
                mat.noise = materialNoise;
                if (roughness) mat.roughnessMap = *roughness;
                if (metallic) mat.metallicMap = *metallic;
            }
            else FALCOR_CHECK(!materialResolution && !samples && !albedo && axis == "none" && !materialNoise && !roughness && !metallic,
                              "Enable material=True to bake material maps and noise.");
            if (fitLod)
            {
                auto& lod = options.lod.emplace();
                lod.fineAmplitude = fineAmplitude.value_or(lod.fineAmplitude);
                lod.fineCorrelationLength = fineLength;
                lod.coarseResolution = coarseResolution;
                lod.coarseMaterialResolution = coarseMaterialResolution;
                lod.spatialFit = spatialFit;
                lod.momentFit = momentFit;
                lod.multiscaleACF = multiscaleACF;
                lod.acfRangeCells = acfRangeCells;
                if (acfSplitLimit)
                {
                    FALCOR_CHECK(multiscaleACF, "Enable multiscale_acf=True to specify acf_split_limit.");
                    lod.acfSplitLimit = *acfSplitLimit;
                }
            }
            else FALCOR_CHECK(!fineAmplitude && !fineLength && !coarseResolution && !coarseMaterialResolution && !spatialFit &&
                              momentFit == "none" && !multiscaleACF && acfRangeCells == 0 && !acfSplitLimit,
                              "Enable fit_lod=True to set the coarse grid or the fine GP prior.");
            return MeshSDF::bake(mesh, output, resolution, padding, options);
        }, pybind11::arg("mesh"), pybind11::arg("output"), pybind11::arg("resolution"),
           pybind11::arg("padding_fraction") = MeshSDF::kDefaultPaddingFraction, pybind11::kw_only(),
           pybind11::arg("material") = false, pybind11::arg("material_resolution") = pybind11::none(),
           pybind11::arg("samples_per_cell") = pybind11::none(), pybind11::arg("albedo") = pybind11::none(),
           pybind11::arg("material_layer_axis") = "none", pybind11::arg("fit_lod") = false,
           pybind11::arg("fine_amplitude") = pybind11::none(), pybind11::arg("fine_correlation_length") = pybind11::none(),
           pybind11::arg("coarse_resolution") = pybind11::none(), pybind11::arg("coarse_material_resolution") = pybind11::none(),
           pybind11::arg("spatial_fit") = false, pybind11::arg("moment_fit") = "none",
           pybind11::arg("material_noise") = false,
           pybind11::arg("roughness_map") = pybind11::none(), pybind11::arg("metallic_map") = pybind11::none(),
           pybind11::arg("multiscale_acf") = false,
           pybind11::arg("acf_range_cells") = 0,
           pybind11::arg("acf_split_limit") = pybind11::none(),
           "Bake an SDF with optional surface material and a fitted coarse GP level. Returns the fine voxel spacing.");
        m.def("bake_gpis_density", &DensityClipmap::bakeGPIS, pybind11::arg("source"), pybind11::arg("grid"),
              pybind11::arg("output"), pybind11::arg("ell"), pybind11::arg("sigma"),
              pybind11::arg("extinction_scale"), pybind11::arg("world_scale"), pybind11::arg("samples_per_voxel") = 1);
        m.def("bake_mountain_gpis", &MountainGPIS::bake, pybind11::arg("mesh"), pybind11::arg("output"),
              pybind11::arg("fine_voxel_size"), pybind11::arg("sigma"), pybind11::arg("ell"),
              pybind11::arg("lattice_spacing_in_ell") = 0.5f, pybind11::arg("kernel_radius_in_ell") = 3.f);
    });
}

LatticeGPISPass::LatticeGPISPass(ref<Device> device, const Properties& props) : RenderPass(device)
{
    mpCamera->setPosition(kReferenceEye);
    mpCamera->setTarget(kReferenceTarget);
    mpCamera->setFocalDistance(1.f);
    // Tungsten's 20-degree field of view is horizontal.
    mpCamera->setFrameWidth(36.f);
    mpCamera->setFocalLength(18.f / std::tan(math::radians(10.f)));
    setProperties(props);
}

void LatticeGPISPass::setProperties(const Properties& props)
{
    const auto known = getProperties();
    for (const auto& [key, value] : props)
        FALCOR_CHECK(known.has(key), "Unknown LatticeGPISPass property '{}'.", key);

    Options options = mOptions;
    props.getTo("sdfFile", options.sdfFile);
    props.getTo("sdfLOD", options.sdfLOD);
    props.getTo("sdfDirectionalKernel", options.sdfDirectionalKernel);
    props.getTo("sdfTransverseMode", options.sdfTransverseMode);
    props.getTo("sdfTransverseFile", options.sdfTransverseFile);
    props.getTo("sdfLocalRateFile", options.sdfLocalRateFile);
    props.getTo("multiscaleACF", options.multiscaleACF);
    props.getTo("sdfSkyLighting", options.sdfSkyLighting);
    props.getTo("sdfSunEnabled", options.sdfSunEnabled);
    props.getTo("shaderballReference", options.shaderballReference);
    props.getTo("useMirrorNEE", options.useMirrorNEE);
    props.getTo("shaderballSize", options.shaderballSize);
    props.getTo("shaderballEnvScale", options.shaderballEnvScale);
    props.getTo("sunriseSky", options.sunriseSky);
    props.getTo("sdfSunDirection", options.sdfSunDirection);
    props.getTo("sdfProbeDirection", options.sdfProbeDirection);
    props.getTo("sdfSunIrradiance", options.sdfSunIrradiance);
    props.getTo("sdfSunSkyScale", options.sdfSunSkyScale);
    props.getTo("sdfUseSceneEnvMap", options.sdfUseSceneEnvMap);
    props.getTo("useNEE", options.useNEE);
    props.getTo("useMIS", options.useMIS);
    props.getTo("importanceSampleEnv", options.importanceSampleEnv);
    props.getTo("sdfGroundEnabled", options.sdfGroundEnabled);
    props.getTo("sdfGroundAlbedo", options.sdfGroundAlbedo);
    props.getTo("sdfGroundHalfExtent", options.sdfGroundHalfExtent);
    props.getTo("sdfMaterialMode", options.sdfMaterialMode);
    props.getTo("sdfBSDF", options.sdfBSDF);
    props.getTo("sdfFixedAlbedo", options.sdfFixedAlbedo);
    props.getTo("sdfFrostbiteDiffuse", options.sdfFrostbiteDiffuse);
    props.getTo("sdfRoughness", options.sdfRoughness);
    props.getTo("sdfMetallic", options.sdfMetallic);
    props.getTo("sdfPrimaryRM", options.sdfPrimaryRM);
    props.getTo("sdfDirectOnly", options.sdfDirectOnly);
    props.getTo("sdfPrimaryAlbedo", options.sdfPrimaryAlbedo);
    props.getTo("sdfPrimaryDistance", options.sdfPrimaryDistance);
    props.getTo("sdfPrimaryNormals", options.sdfPrimaryNormals);
    props.getTo("meshFile", options.meshFile);
    props.getTo("mountainGPISFile", options.mountainGPISFile);
    props.getTo("mountainLOD", options.mountainLOD);
    props.getTo("mountainPrimaryNormals", options.mountainPrimaryNormals);
    props.getTo("cloudLODFile", options.cloudLODFile);
    props.getTo("cloudLOD", options.cloudLOD);
    props.getTo("cloudPairSpacing", options.cloudPairSpacing);
    props.getTo("cloudDensityFile", options.cloudDensityFile);
    props.getTo("clipmapResolution", options.clipmapResolution);
    props.getTo("clipmapLevels", options.clipmapLevels);
    props.getTo("clipmapUpdateBudgetMs", options.clipmapUpdateBudgetMs);
    const bool otherSource = (props.has("meshFile") && !options.meshFile.empty()) ||
                             (props.has("sdfFile") && !options.sdfFile.empty()) ||
                             (props.has("cloudDensityFile") && !options.cloudDensityFile.empty()) ||
                             (props.has("mountainGPISFile") && options.usesBakedMountain());
    if (props.has("cloudLODFile") && options.usesBakedCloud())
    {
        FALCOR_CHECK(!otherSource, "A baked cloud LOD asset is a standalone field. Choose one geometry source.");
        options.meshFile.clear();
        options.sdfFile.clear();
        options.cloudDensityFile.clear();
        options.mountainGPISFile.clear();
    }
    else if (otherSource) options.cloudLODFile.clear();
    FALCOR_CHECK(!(props.has("sdfFile") && props.has("meshFile") && !options.sdfFile.empty() && !options.meshFile.empty()),
                 "Choose a single geometry source, either meshFile or sdfFile.");
    if (props.has("sdfFile") && !options.sdfFile.empty()) options.meshFile.clear();
    if (props.has("meshFile") && !options.meshFile.empty()) options.sdfFile.clear();
    if (props.has("mountainGPISFile") && options.usesBakedMountain()) options.sdfFile.clear();
    else if (props.has("sdfFile") && !options.sdfFile.empty()) options.mountainGPISFile.clear();
    if (options.meshFile != mOptions.meshFile) options.baseColorTexture.clear();
    props.getTo("baseColorTexture", options.baseColorTexture);
    FALCOR_CHECK(options.baseColorTexture.empty() || !options.meshFile.empty(), "A base-color texture requires a mesh file.");
    props.getTo("gridName", options.gridName);
    props.getTo("kernelMode", options.kernelMode);
    props.getTo("correlationLength", options.correlationLength);
    props.getTo("amplitude", options.amplitude);
    props.getTo("correlationLengthEnd", options.correlationLengthEnd);
    props.getTo("amplitudeEnd", options.amplitudeEnd);
    props.getTo("heightRange", options.heightRange);
    props.getTo("latticeSpacingInEll", options.latticeSpacingInEll);
    props.getTo("latticeMode", options.latticeMode);
    props.getTo("weaveMode", options.weaveMode);
    props.getTo("weaveDual", options.weaveDual);
    props.getTo("jointMaterialMode", options.jointMaterialMode);
    props.getTo("jointRaySpacing", options.jointRaySpacing);
    props.getTo("jointClipToBounds", options.jointClipToBounds);
    props.getTo("latticeBaseEll", options.latticeBaseEll);
    props.getTo("latticePairCapacity", options.latticePairCapacity);
    props.getTo("latticeKnotSubdivisions", options.latticeKnotSubdivisions);
    props.getTo("latticeAdaptiveSteps", options.latticeAdaptiveSteps);
    props.getTo("latticeNodeSigma", options.latticeNodeSigma);
    props.getTo("sdfShadowAnyHit", options.sdfShadowAnyHit);
    props.getTo("kernelRadiusInEll", options.kernelRadiusInEll);
    props.getTo("fieldBlendWidth", options.fieldBlendWidth);
    props.getTo("fieldBandSigma", options.fieldBandSigma);
    props.getTo("tabulatedOctree", options.tabulatedOctree);
    props.getTo("tabulatedOctreeLeafSize", options.tabulatedOctreeLeafSize);
    props.getTo("tabulatedOctreeSigma", options.tabulatedOctreeSigma);
    props.getTo("randomLatticePhase", options.randomLatticePhase);
    props.getTo("densityFirst", options.densityFirst);
    props.getTo("cloudStationaryLUT", options.cloudStationaryLUT);
    props.getTo("refineDensityRoots", options.refineDensityRoots);
    props.getTo("visualizeClipmap", options.visualizeClipmap);
    props.getTo("surfaceEnabled", options.surfaceEnabled);
    props.getTo("cloudEnabled", options.cloudEnabled);
    props.getTo("cloudCenter", options.cloudCenter);
    props.getTo("cloudRadii", options.cloudRadii);
    props.getTo("cloudCorrelationLength", options.cloudCorrelationLength);
    props.getTo("cloudAmplitude", options.cloudAmplitude);
    props.getTo("cloudMeanOffset", options.cloudMeanOffset);
    props.getTo("cloudColor", options.cloudColor);
    props.getTo("cloudDensityGrid", options.cloudDensityGrid);
    props.getTo("densityUseClipmap", options.densityUseClipmap);
    props.getTo("densityClipmapResolution", options.densityClipmapResolution);
    props.getTo("densityClipmapLevels", options.densityClipmapLevels);
    props.getTo("cloudExtinctionScale", options.cloudExtinctionScale);
    props.getTo("cloudDensityWorldScale", options.cloudDensityWorldScale);
    props.getTo("cloudDensityTranslation", options.cloudDensityTranslation);
    props.getTo("useRussianRoulette", options.useRussianRoulette);
    props.getTo("russianRouletteStartBounce", options.russianRouletteStartBounce);
    props.getTo("seed", options.seed);
    setOptions(std::move(options), props);
}

void LatticeGPISPass::setOptions(Options options, const Properties& props)
{
    auto resolve = [](const std::filesystem::path& file)
    {
        auto path = AssetResolver::getDefaultResolver().resolvePath(file);
        FALCOR_CHECK(!path.empty(), "Cannot find asset '{}'.", file);
        return path;
    };

    const bool useMesh = !options.meshFile.empty();
    const bool unified = options.usesUnifiedField();
    const bool baked = options.usesFixedVolume();
    const bool bakedCloud = options.usesBakedCloud();
    FALCOR_CHECK(!unified || baked || (useMesh && !options.cloudDensityFile.empty()),
                 "The spatial kernel requires a baked volume or a mesh and cloud density grid.");
    FALCOR_CHECK(!options.usesBakedMountain() || (!options.cloudEnabled && options.surfaceEnabled),
                 "A baked mountain represents the surface alone. Enable surfaceEnabled and disable cloudEnabled.");
    const bool modeChanged = useMesh != bool(mpMesh) || unified != mOptions.usesUnifiedField() ||
                             baked != bool(mpFixedVolume) || bakedCloud != mOptions.usesBakedCloud();
    auto mesh = mpMesh;
    auto texture = mpBaseColor;
    auto surfaceUV = mSurfaceUV;
    std::unique_ptr<MeshClipmap> newClipmap;
    std::unique_ptr<SdfField> newField;
    std::unique_ptr<MountainGPISVolume> newVolume;
    const bool wantCoarse = options.sdfLOD == SdfLOD::Filtered || options.sdfLOD == SdfLOD::MeanOnly;
    if (bakedCloud && (modeChanged || props.has("cloudLODFile") || options.cloudLOD != mOptions.cloudLOD))
        newVolume = std::make_unique<MountainGPISVolume>(mpDevice, resolve(options.cloudLODFile), options.cloudLOD);
    if (options.usesBakedMountain() && (modeChanged || props.has("mountainGPISFile") || options.mountainLOD != mOptions.mountainLOD))
        newVolume = std::make_unique<MountainGPISVolume>(mpDevice, resolve(options.mountainGPISFile), options.mountainLOD);
    if (useMesh)
    {
        const bool explicitTexture = !options.baseColorTexture.empty();
        const bool reloadMesh = !mesh || props.has("meshFile") || (explicitTexture && !mesh->hasTexCoords());
        if (reloadMesh) mesh = std::make_shared<MeshDistanceField>(resolve(options.meshFile), explicitTexture);
        if (reloadMesh || props.has("baseColorTexture"))
        {
            if (reloadMesh) surfaceUV = {};
            auto path = mesh->getBaseColorTexturePath();
            if (explicitTexture)
            {
                FALCOR_CHECK(mesh->hasTexCoords(), "The mesh '{}' needs UV coordinates to apply a base-color texture.", options.meshFile);
                path = resolve(resolve(options.meshFile).parent_path() / options.baseColorTexture);
            }
            texture = nullptr;
            if (!path.empty() && mesh->hasTexCoords())
            {
                texture = Texture::createFromFile(mpDevice, path, true, true);
                if (!texture || texture->getType() != Resource::Type::Texture2D || texture->getArraySize() != 1)
                {
                    FALCOR_CHECK(!explicitTexture, "Could not load '{}' as a 2D base-color texture.", path);
                    logWarning("Lattice GPIS could not load mesh base-color texture '{}'.", path);
                    texture = nullptr;
                }
            }
            if (texture)
            {
                if (!surfaceUV.nodes) surfaceUV = mesh->createSurfaceUVBuffers(mpDevice);
                if (!mpMeshSampler) mpMeshSampler = mpDevice->createSampler(Sampler::Desc());
            }
            else surfaceUV = {};
        }
        const bool layoutChanged = reloadMesh || modeChanged || options.clipmapResolution != mOptions.clipmapResolution ||
                                   options.clipmapLevels != mOptions.clipmapLevels;
        if (!baked && unified)
        {
            auto parameters = options.unifiedParameters();
            if (layoutChanged || props.has("cloudDensityFile") || options.cloudDensityGrid != mOptions.cloudDensityGrid ||
                !(parameters == mOptions.unifiedParameters()))
                newClipmap = UnifiedGPISField::create(mpDevice, mesh, resolve(options.cloudDensityFile), options.cloudDensityGrid,
                                                      options.clipmapResolution, options.clipmapLevels, parameters);
        }
        else if (!baked && layoutChanged)
            newClipmap = std::make_unique<MeshClipmap>(mpDevice, mesh, options.clipmapResolution, options.clipmapLevels);
    }
    else if (!baked && (!mpField || (!options.sdfFile.empty() && props.has("sdfFile")) ||
             options.sdfFile != mOptions.sdfFile || options.gridName != mOptions.gridName))
    {
        auto path = options.sdfFile.empty() ? std::filesystem::path() : resolve(options.sdfFile);
        newField = std::make_unique<SdfField>(mpDevice, path, options.gridName, wantCoarse);
    }
    auto* field = useMesh || baked ? nullptr : (newField ? newField.get() : mpField.get());
    const bool hasLevels = field && field->hasLevels();
    const bool tabulated = field && field->tabulated();
    const bool weave = tabulated && field->tabulated()->hasWeave();
    const bool joint = tabulated && field->tabulated()->hasJointGrid();
    const bool wasJoint = mpField && mpField->tabulated() && mpField->tabulated()->hasJointGrid();
    FALCOR_CHECK(options.jointMaterialMode <= 2, "Expected jointMaterialMode in [0, 2].");
    const bool wasWeave = mpField && mpField->tabulated() && mpField->tabulated()->hasWeave();
    FALCOR_CHECK(options.weaveMode <= 4, "Expected weaveMode in [0, 4].");
    // Use the stationary piece evaluator. The sheet supplies its own pair
    // of lengths, independent of the ordinary two-level scale ladder.
    if (joint)
    {
        // Both full tensors vary within a cell. Single-kernel interval
        // predictors, cached knot jets and the stationary ladder do not apply.
        options.latticeMode = options.latticeKnotSubdivisions = options.latticeAdaptiveSteps = 0;
        options.latticeNodeSigma = 0.f;
    }
    else if (weave) options.latticeMode = 2;
    else if ((!tabulated || wasWeave) && !props.has("latticeMode")) options.latticeMode = 0;
    FALCOR_CHECK(options.latticeKnotSubdivisions <= 2, "latticeKnotSubdivisions must be 0, 1 or 2.");
    FALCOR_CHECK(options.cloudPairSpacing <= 2, "cloudPairSpacing must be 0 (shared), 1 (separate) or 2 (cached).");
    FALCOR_CHECK(options.latticeAdaptiveSteps == 0 || options.latticeAdaptiveSteps == 2 || options.latticeAdaptiveSteps == 4,
                 "latticeAdaptiveSteps must be 0, 2 or 4.");
    uint32_t knotSubdivisions = options.latticeKnotSubdivisions;
    if (!tabulated || options.latticeMode || !knotSubdivisions ||
        !field->tabulated()->supportsKnotCache(options.latticeSpacingInEll / knotSubdivisions))
        knotSubdivisions = 0;
    FALCOR_CHECK(options.latticeMode <= 2 && (tabulated || !options.latticeMode),
                 "latticeMode must be 0 (single), 1 (two-level) or 2 (gradient matched). Modes 1 and 2 require a .gpis field.");
    FALCOR_CHECK(all(isfinite(options.latticeBaseEll)) && all(options.latticeBaseEll >= 0.f),
                 "latticeBaseEll must contain two finite nonnegative lengths. Zero selects the object's minimum.");
    if (tabulated)
        field->tabulated()->validateLattice(options.latticeSpacingInEll, options.kernelRadiusInEll, options.latticeMode != 0,
                                           options.latticeBaseEll, std::max(1u, knotSubdivisions));
    FALCOR_CHECK(!tabulated || (options.surfaceEnabled && !options.cloudEnabled), "A tabulated GPIS scene contains its own objects.");
    FALCOR_CHECK(!field || options.kernelMode != KernelMode::Spatial || hasLevels || tabulated,
                 "A spatial SDF kernel requires an SDF asset baked with fitted LODs.");
    const bool coarse = hasLevels && (wantCoarse || (options.sdfLOD == SdfLOD::Auto && !newField && mCoarseSdf));
    const auto* sdfLevel = field ? field->level(mpDevice, coarse) : nullptr;
    FALCOR_CHECK(options.sdfTransverseMode <= 7, "sdfTransverseMode must be in [0,7].");
    FALCOR_CHECK(!options.sdfTransverseMode ||
                 (options.sdfLOD == SdfLOD::Filtered && sdfLevel && (options.sdfTransverseMode == 7 ||
                  (options.sdfDirectionalKernel && sdfLevel->hasSpatialFit() && sdfLevel->hasGradientMoments()))),
                 "Use a fixed filtered SDF with directional gradient moments for gradient replacement.");
    ref<Buffer> transverseLookup, transverseAxes;
    if (options.sdfTransverseMode >= 2 && options.sdfTransverseMode != 5)
    {
        FALCOR_CHECK(!options.sdfTransverseFile.empty(), "Provide sdfTransverseFile for transverse modes 2-4 and 6-7.");
        if (newField || !mpTransverseLookup || props.has("sdfTransverseFile"))
            loadTransverseAxes(mpDevice, resolve(options.sdfTransverseFile), sdfLevel->cells(), transverseLookup, transverseAxes);
        else
        {
            transverseLookup = mpTransverseLookup;
            transverseAxes = mpTransverseAxes;
        }
    }
    auto material = field && options.sdfMaterialMode != SdfMaterialMode::Legacy ? field->material(mpDevice, coarse) : nullptr;
    ref<Buffer> localLookup, localRates;
    uint32_t localChannels = 0;
    FALCOR_CHECK(options.sdfLocalRateFile.empty() || options.sdfTransverseMode == 7, "Local rates require shading mode 7.");
    if (options.sdfTransverseMode == 7)
    {
        FALCOR_CHECK(material && options.sdfMaterialMode == SdfMaterialMode::Mean,
                     "Shading mode 7 requires a canopy field with mean albedo.");
        if (!options.sdfLocalRateFile.empty())
        {
            FALCOR_CHECK(sdfLevel->hasMixture(), "Local canopy rates require the shared mixture as the wood reference.");
            if (newField || !mpLocalRates || props.has("sdfLocalRateFile"))
                localChannels = loadLocalRates(mpDevice, resolve(options.sdfLocalRateFile), sdfLevel->cells(), localLookup, localRates);
            else
            {
                localLookup = mpLocalLookup;
                localRates = mpLocalRates;
                localChannels = mLocalChannels;
            }
        }
    }
    const bool useDensity = !unified && !options.cloudDensityFile.empty();
    std::unique_ptr<DensityClipmap> newDensity;
    if (useDensity && (!mpDensityClipmap || props.has("cloudDensityFile") || options.cloudDensityGrid != mOptions.cloudDensityGrid ||
                       options.densityUseClipmap != mOptions.densityUseClipmap ||
                       (options.densityUseClipmap && (options.densityClipmapLevels != mOptions.densityClipmapLevels ||
                                                     options.densityClipmapResolution != mOptions.densityClipmapResolution))))
        newDensity = std::make_unique<DensityClipmap>(mpDevice, resolve(options.cloudDensityFile), options.cloudDensityGrid,
                                                       options.densityClipmapResolution, options.densityClipmapLevels, options.densityUseClipmap);
    const bool frameDensity = newDensity && options.cloudEnabled && (!mpDensityClipmap || props.has("cloudDensityFile"));
    const auto bounds = newVolume ? newVolume->bounds() : newClipmap ? newClipmap->getBounds() :
                        newField ? newField->getBounds() : getFieldBounds();
    options.validate(bounds, useDensity ? (newDensity ? newDensity.get() : mpDensityClipmap.get()) : nullptr, hasLevels || tabulated);
    if (bakedCloud)
    {
        const auto& volume = newVolume ? *newVolume : *mpFixedVolume;
        const float spacing = options.latticeSpacingInEll * volume.minEll();
        FALCOR_CHECK(std::isfinite(spacing) && spacing > 0.f && options.latticeSpacingInEll < volume.kernelRadiusInEll(),
                     "Cloud lattice spacing must be positive and smaller than the kernel support radius.");
        const auto e = volume.bounds().extent();
        const double reach = std::hypot(double(e.x), double(e.y), double(e.z)) + double(volume.kernelRadiusInEll()) * volume.maxEll();
        FALCOR_CHECK(reach / spacing < 8388608., "Cloud lattice spacing exceeds float index precision.");
        if (volume.isFixedCloudGrid())
        {
            FALCOR_CHECK(std::isfinite(options.fieldBandSigma) && options.fieldBandSigma >= 0.f,
                         "Cloud band width in sigma must be finite and nonnegative.");
            const float longSpacing = options.cloudPairSpacing ? options.latticeSpacingInEll * volume.maxEll() : spacing;
            FALCOR_CHECK(std::isfinite(longSpacing) && longSpacing > 0.f &&
                         double(volume.kernelRadiusInEll()) * volume.maxEll() / longSpacing <= 32768.,
                         "The fixed cloud kernel support radius must span at most 32768 lattice intervals.");
        }
    }
    if (tabulated && options.tabulatedOctree)
    {
        field->tabulated()->prepareOctree(mpDevice, options.tabulatedOctreeSigma, options.tabulatedOctreeLeafSize);
        if (options.usesTabulatedNodeBounds())
            field->tabulated()->prepareNodeBounds(mpDevice, options.latticeSpacingInEll, options.kernelRadiusInEll);
    }
    const bool adaptive = tabulated && options.latticeAdaptiveSteps && !options.latticeMode && !options.latticeKnotSubdivisions;
    ref<Buffer> adaptiveKernels;
    if (adaptive)
    {
        const bool rebuild = newField || !mOptions.latticeAdaptiveSteps || mOptions.latticeMode || mOptions.latticeKnotSubdivisions ||
                             options.latticeSpacingInEll != mOptions.latticeSpacingInEll || options.kernelRadiusInEll != mOptions.kernelRadiusInEll;
        adaptiveKernels = rebuild ? field->tabulated()->buildAdaptiveKernels(mpDevice, options.latticeSpacingInEll, options.kernelRadiusInEll)
                                  : mpAdaptiveKernels;
    }
    if ((!unified && !sdfLevel && !tabulated) || options.latticeMode) updateStationaryWeights(options);
    const bool spatialChanged = (sdfLevel && sdfLevel->hasSpatialFit()) != (mpSdfLevel && mpSdfLevel->hasSpatialFit()) ||
                                (sdfLevel && sdfLevel->hasSignedPhase()) != (mpSdfLevel && mpSdfLevel->hasSignedPhase()) ||
                                (sdfLevel && sdfLevel->hasKernelPair()) != (mpSdfLevel && mpSdfLevel->hasKernelPair()) ||
                                (sdfLevel && sdfLevel->hasMixture()) != (mpSdfLevel && mpSdfLevel->hasMixture()) ||
                                (sdfLevel && sdfLevel->hasMultiscaleACF() && options.sdfDirectionalKernel && options.multiscaleACF) !=
                                (mpSdfLevel && mpSdfLevel->hasMultiscaleACF() && mOptions.sdfDirectionalKernel && mOptions.multiscaleACF) ||
                                (sdfLevel && sdfLevel->hasGradientMoments()) != (mpSdfLevel && mpSdfLevel->hasGradientMoments()) ||
                                (newVolume && mpFixedVolume && (newVolume->hasSpatialFit() != mpFixedVolume->hasSpatialFit() ||
                                  newVolume->isFixedCloudGrid() != mpFixedVolume->isFixedCloudGrid() ||
                                  newVolume->hasCloudPair() != mpFixedVolume->hasCloudPair()));
    if (modeChanged || spatialChanged || weave != wasWeave || joint != wasJoint || tabulated != bool(mpField && mpField->tabulated()) ||
        options.sdfTransverseMode != mOptions.sdfTransverseMode ||
        localChannels != mLocalChannels || options.jointClipToBounds != mOptions.jointClipToBounds ||
        options.latticeMode != mOptions.latticeMode || options.latticePairCapacity != mOptions.latticePairCapacity ||
        options.cloudPairSpacing != mOptions.cloudPairSpacing ||
        knotSubdivisions != mActiveKnotSubdivisions || (knotSubdivisions && newField) ||
        options.latticeAdaptiveSteps != mOptions.latticeAdaptiveSteps || bool(adaptiveKernels) != bool(mpAdaptiveKernels) ||
        options.usesTabulatedNodeBounds() != mOptions.usesTabulatedNodeBounds() ||
        options.usesClipNodeBounds() != mOptions.usesClipNodeBounds() ||
        options.sdfShadowAnyHit != mOptions.sdfShadowAnyHit ||
        options.sdfSkyLighting != mOptions.sdfSkyLighting || options.sdfSunEnabled != mOptions.sdfSunEnabled ||
        options.shaderballReference != mOptions.shaderballReference ||
        options.useMirrorNEE != mOptions.useMirrorNEE ||
        options.sdfGroundEnabled != mOptions.sdfGroundEnabled ||
        options.sunriseSky != mOptions.sunriseSky || options.randomLatticePhase != mOptions.randomLatticePhase ||
        options.decodesDensity() != mOptions.decodesDensity() || options.refineDensityRoots != mOptions.refineDensityRoots ||
        bool(sdfLevel) != bool(mpSdfLevel) || bool(material) != bool(mpSdfMaterial) || options.showsClipmapVoxels() != mOptions.showsClipmapVoxels() ||
        options.usesDualFieldShader() != mOptions.usesDualFieldShader() ||
        options.usesDensityShader() != mOptions.usesDensityShader() || bool(texture) != bool(mpBaseColor))
        mpTrace = nullptr;
    if (options.cloudStationaryLUT != mOptions.cloudStationaryLUT)
    {
        mpDensityMeanTable.reset();
        if (options.decodesDensity()) mpTrace = nullptr;
    }
    mActiveKnotSubdivisions = knotSubdivisions;
    mpAdaptiveKernels = std::move(adaptiveKernels);
    mOptions = std::move(options);
    mError.clear();
    mReset = true;
    if (newDensity) mpDensityClipmap = std::move(newDensity);
    if (!useDensity) mpDensityClipmap.reset();
    if (!useMesh) { texture = nullptr; surfaceUV = {}; }
    mpBaseColor = std::move(texture);
    mSurfaceUV = std::move(surfaceUV);
    mpMesh = useMesh ? std::move(mesh) : nullptr;
    if (newVolume) mpFixedVolume = std::move(newVolume);
    if (!baked) mpFixedVolume.reset();
    if (newClipmap) mpClipmap = std::move(newClipmap);
    if (!useMesh || baked) mpClipmap.reset();
    if (newField) mpField = std::move(newField);
    mpSdfLevel = sdfLevel;
    mpTransverseLookup = std::move(transverseLookup);
    mpTransverseAxes = std::move(transverseAxes);
    mpLocalLookup = std::move(localLookup);
    mpLocalRates = std::move(localRates);
    mLocalChannels = localChannels;
    mCoarseSdf = coarse;
    mpSdfMaterial = std::move(material);
    if (useMesh || baked) mpField.reset();
    if (!mpScene && (frameDensity || (useMesh && (modeChanged || props.has("meshFile"))) ||
                     (baked && (modeChanged || props.has("mountainGPISFile") || props.has("cloudLODFile"))))) frameField();
    mFileInput = (useMesh ? mOptions.meshFile : mOptions.sdfFile).string();
    mGridInput = mOptions.gridName;
    mTextureInput = mOptions.baseColorTexture.string();
    mDensityFileInput = mOptions.cloudDensityFile.string();
    mDensityGridInput = mOptions.cloudDensityGrid;
}

UnifiedGPISParameters LatticeGPISPass::Options::unifiedParameters() const
{
    UnifiedGPISParameters p;
    p.surfaceAmplitude = amplitude;
    p.surfaceLength = correlationLength;
    p.cloudAmplitude = cloudAmplitude;
    p.cloudLength = cloudCorrelationLength;
    p.extinctionScale = cloudExtinctionScale;
    p.densityWorldScale = cloudDensityWorldScale;
    p.densityTranslation = cloudDensityTranslation;
    p.blendWidth = fieldBlendWidth;
    p.surfaceEnabled = surfaceEnabled;
    p.cloudEnabled = cloudEnabled;
    p.densityFirst = decodesDensity();
    // Raw density nodes are independent of the conversion chosen at shading time.
    p.cloudStationaryLUT = cloudStationaryLUT && !p.densityFirst;
    return p;
}

AABB LatticeGPISPass::Options::cloudBounds(const DensityClipmap* density) const
{
    if (!density)
        return AABB(cloudCenter - cloudRadii, cloudCenter + cloudRadii);
    const auto b = density->getBounds();
    return AABB(b.minPoint * cloudDensityWorldScale + cloudDensityTranslation, b.maxPoint * cloudDensityWorldScale + cloudDensityTranslation);
}

void LatticeGPISPass::Options::validate(const AABB& bounds, const DensityClipmap* density, bool bakedSdf) const
{
    // The ring uses signed indices masked by capacity - 1. At 8x8 threads
    // per group, 64 pairs of floats per ray consume 32 KiB of shared memory.
    FALCOR_CHECK(latticePairCapacity == 16 || latticePairCapacity == 32 || latticePairCapacity == 64,
                 "latticePairCapacity must be 16, 32 or 64 Gaussian pairs per ray.");
    FALCOR_CHECK(all(sdfFixedAlbedo == float3(-1.f)) || (all(sdfFixedAlbedo >= 0.f) && all(sdfFixedAlbedo <= 1.f)),
                 "Expected sdfFixedAlbedo in [0, 1] or (-1, -1, -1) for the asset material.");
    FALCOR_CHECK(sdfRoughness >= 0.f && sdfRoughness <= 1.f && sdfMetallic >= 0.f && sdfMetallic <= 1.f,
                 "SDF roughness and metallic must be in [0, 1].");
    if (sdfGroundEnabled)
    {
        FALCOR_CHECK(all(sdfGroundAlbedo >= 0.f) && all(sdfGroundAlbedo <= 1.f), "Ground albedo must be in [0, 1].");
        FALCOR_CHECK(std::isfinite(sdfGroundHalfExtent) && sdfGroundHalfExtent > 0.f, "Ground half extent must be finite and positive.");
    }
    if (sdfSunEnabled)
    {
        FALCOR_CHECK(std::isfinite(length(sdfSunDirection)) && length(sdfSunDirection) > 1.e-6f,
                     "sdfSunDirection must be a finite, nonzero direction towards the sun.");
        FALCOR_CHECK(all(isfinite(sdfSunIrradiance)) && all(sdfSunIrradiance >= 0.f),
                     "Sun irradiance must be finite and nonnegative.");
    }
    if (sdfSunEnabled || (sdfSkyLighting && sdfUseSceneEnvMap))
        FALCOR_CHECK(std::isfinite(sdfSunSkyScale) && sdfSunSkyScale >= 0.f, "Sky scale must be finite and nonnegative.");
    FALCOR_CHECK(shaderballSize > 0.f && std::isfinite(shaderballSize) && shaderballEnvScale >= 0.f && std::isfinite(shaderballEnvScale),
                 "Expected a finite positive shaderballSize and a finite nonnegative shaderballEnvScale.");
    FALCOR_CHECK(russianRouletteStartBounce >= 1 && russianRouletteStartBounce <= 20,
                 "Russian roulette start bounce must be in [1, 20].");
    // Fixed assets validate their bounds, sampled parameters and world-space knot precision on load.
    if (usesBakedCloud())
        FALCOR_CHECK(all(cloudColor >= 0.f) && all(cloudColor <= 1.f), "Cloud albedo must be in [0, 1].");
    if (usesFixedVolume()) return;
    FALCOR_CHECK(std::isfinite(clipmapUpdateBudgetMs) && clipmapUpdateBudgetMs >= 0.f,
                 "Clipmap update budget must be finite and nonnegative.");
    FALCOR_CHECK(std::isfinite(tabulatedOctreeSigma) && tabulatedOctreeSigma > 0.f, "Tabulated octree band must be finite and positive.");
    FALCOR_CHECK(tabulatedOctreeLeafSize == 1 || tabulatedOctreeLeafSize == 4, "tabulatedOctreeLeafSize must be 1 or 4.");
    FALCOR_CHECK(std::isfinite(latticeNodeSigma) && latticeNodeSigma >= 0.f, "latticeNodeSigma must be finite and nonnegative.");
    FALCOR_CHECK(std::isfinite(fieldBandSigma) && fieldBandSigma >= 0.f, "Field band width in sigma must be finite and nonnegative.");
    FALCOR_CHECK(std::isfinite(cloudExtinctionScale) && cloudExtinctionScale >= 0.f, "Cloud extinction scale must be finite and nonnegative.");
    FALCOR_CHECK(std::isfinite(cloudDensityWorldScale) && cloudDensityWorldScale > 0.f && std::isfinite(1.f / cloudDensityWorldScale),
                 "Cloud density world scale must be finite and positive.");
    FALCOR_CHECK(densityClipmapResolution >= 9 && densityClipmapResolution <= 129 &&
                 ((densityClipmapResolution - 1) & (densityClipmapResolution - 2)) == 0 &&
                 densityClipmapLevels >= 1 && densityClipmapLevels <= 12,
                 "Density clipmaps require 9, 17, 33, 65 or 129 nodes per axis and 1 to 12 levels.");
    FALCOR_CHECK(!cloudDensityGrid.empty(), "Cloud density grid name must not be empty.");
    const AABB cloud = cloudBounds(density);
    for (int axis = 0; axis < 3; ++axis)
    {
        const float lo = cloudCenter[axis] - cloudRadii[axis];
        const float hi = cloudCenter[axis] + cloudRadii[axis];
        FALCOR_CHECK(std::isfinite(lo) && std::isfinite(hi) && lo < hi,
                     "The cloud center and radii must define positive, finite world-space intervals.");
        FALCOR_CHECK(cloudColor[axis] >= 0.f && cloudColor[axis] <= 1.f, "Cloud albedo must be in [0, 1].");
        FALCOR_CHECK(std::isfinite(cloudDensityTranslation[axis]) && std::isfinite(cloud.minPoint[axis]) &&
                     std::isfinite(cloud.maxPoint[axis]) && cloud.minPoint[axis] < cloud.maxPoint[axis],
                     "Cloud density bounds must be finite and representable after placement.");
    }
    FALCOR_CHECK(std::isfinite(cloudCorrelationLength) && cloudCorrelationLength > 0.f &&
                 std::isfinite(cloudAmplitude) && cloudAmplitude >= 0.f && std::isfinite(cloudMeanOffset),
                 "Cloud correlation length must be finite and positive, amplitude finite and nonnegative, and mean offset finite.");
    if (density)
    {
        const float factor = 2.506628275f * cloudCorrelationLength * cloudExtinctionScale;
        FALCOR_CHECK(std::isfinite(factor) && std::isfinite(factor * density->getMaxDensity()),
                     "The product of cloud correlation length, extinction scale and maximum density exceeds float precision.");
    }
    const auto cloudExtent = cloud.extent();
    const double cloudDiameter = density ? std::hypot(double(cloudExtent.x), double(cloudExtent.y), double(cloudExtent.z))
                                         : 2.0 * std::max({cloudRadii.x, cloudRadii.y, cloudRadii.z});
    const float cloudSpacing = 0.5f * cloudCorrelationLength;
    FALCOR_CHECK(std::isfinite(float(cloudDiameter)) &&
                 (cloudAmplitude == 0.f || (cloudSpacing > 0.f && cloudDiameter / cloudSpacing + 6.0 < 8388608.0)),
                 "The cloud diameter must be finite and its lattice knots representable at this correlation length.");
    if (bakedSdf) return; // The SDF volume validates its own per-level kernel and lattice spacing.
    FALCOR_CHECK(
        std::isfinite(correlationLength) && correlationLength > 0.f && std::isfinite(correlationLengthEnd) && correlationLengthEnd > 0.f,
        "LatticeGPISPass requires finite, positive correlation lengths."
    );
    FALCOR_CHECK(
        std::isfinite(amplitude) && amplitude >= 0.f && std::isfinite(amplitudeEnd) && amplitudeEnd >= 0.f,
        "LatticeGPISPass requires finite, nonnegative amplitudes."
    );
    const float heightSpan = heightRange.y - heightRange.x;
    FALCOR_CHECK(std::isfinite(heightSpan) && heightSpan > 0.f, "heightRange must have a finite, positive span.");
    FALCOR_CHECK(std::isfinite(latticeSpacingInEll) && latticeSpacingInEll > 0.f, "Lattice spacing must be finite and positive.");
    FALCOR_CHECK(
        std::isfinite(kernelRadiusInEll) && kernelRadiusInEll > latticeSpacingInEll,
        "The kernel support radius must be finite and greater than the lattice spacing."
    );
    const float endLength = usesUnifiedField() ? cloudCorrelationLength :
                            (kernelMode == KernelMode::Linear ? correlationLengthEnd : correlationLength);
    const float spacing = latticeSpacingInEll * std::min(correlationLength, endLength);
    FALCOR_CHECK(std::isfinite(spacing) && spacing > 0.f, "The world-space lattice spacing must be finite and positive.");
    const bool varying = usesUnifiedField() || hasVaryingKernel();
    const float radiusInCells = std::ceil(kernelRadiusInEll / latticeSpacingInEll);
    FALCOR_CHECK(
        varying || (radiusInCells >= 2.f && radiusInCells <= 32768.f),
        "The stationary kernel support radius must span 2 to 32768 lattice intervals after rounding up."
    );
    const double support = varying ? double(kernelRadiusInEll) * std::max(correlationLength, endLength) : double(radiusInCells) * spacing;
    FALCOR_CHECK(std::isfinite(float(support)), "The world-space kernel support radius exceeds float precision.");
    const auto extent = bounds.extent();
    const double diagonal = std::hypot(double(extent.x), double(extent.y), double(extent.z));
    // Above 2^23 a float index has no fractional bits, so the GPU cannot interpolate adjacent knots.
    FALCOR_CHECK(
        (diagonal + support) / spacing < 8388608.0, "The field and kernel support exceed float lattice index precision at this spacing."
    );
}

void LatticeGPISPass::updateStationaryWeights(const Options& options)
{
    // Both modes share the shader layout. Keep a valid binding even when the first field has a varying kernel.
    const bool placeholder = !options.latticeMode && options.hasVaryingKernel();
    if (placeholder && mpStationaryWeights)
        return;
    const Options defaults;
    const auto& kernel = placeholder ? defaults : options;
    const float h = kernel.latticeSpacingInEll;
    const int radius = int(std::ceil(kernel.kernelRadiusInEll / h));
    if (h == mStationarySpacingInEll && radius == mStationaryRadius)
        return;

    // Dimensionless convolution weights and derivatives per lattice interval. The last knot is (0,0).
    std::vector<float2> weights(radius + 1, float2(0.f));
    const float normalization = std::sqrt(h) * 0.893243841738f;
    double valueVariance = 0.0, slopeVariance = 0.0;
    for (int i = 0; i < radius; ++i)
    {
        const float x = float(i) * h;
        const float value = normalization * std::exp(-x * x);
        const float slope = -2.f * x * h * value;
        weights[i] = float2(value, slope);
        const double multiplicity = i == 0 ? 1.0 : 2.0;
        valueVariance += multiplicity * value * value;
        slopeVariance += multiplicity * slope * slope;
    }
    const float2 invVariance(float(1.0 / valueVariance), float(1.0 / slopeVariance));
    FALCOR_CHECK(
        std::isfinite(invVariance.x) && std::isfinite(invVariance.y),
        "The lattice spacing and support cannot resolve the stationary field value and slope at a knot."
    );

    mpStationaryWeights = mpDevice->createStructuredBuffer(
        sizeof(float2), uint32_t(weights.size()), ResourceBindFlags::ShaderResource, MemoryType::DeviceLocal, weights.data()
    );
    mStationarySpacingInEll = h;
    mStationaryRadius = radius;
    // Preserve the original shader's reference conditioning constants for its default stencil.
    mStationaryInvVariance = h == 0.5f && radius == 6 ? float2(1.000000007f, 4.000002577f) : invVariance;
}

Properties LatticeGPISPass::getProperties() const
{
    Properties props;
    props["sdfFile"] = mOptions.sdfFile;
    props["sdfLOD"] = mOptions.sdfLOD;
    props["sdfDirectionalKernel"] = mOptions.sdfDirectionalKernel;
    props["sdfTransverseMode"] = mOptions.sdfTransverseMode;
    props["sdfTransverseFile"] = mOptions.sdfTransverseFile;
    props["sdfLocalRateFile"] = mOptions.sdfLocalRateFile;
    props["multiscaleACF"] = mOptions.multiscaleACF;
    props["sdfSkyLighting"] = mOptions.sdfSkyLighting;
    props["sdfSunEnabled"] = mOptions.sdfSunEnabled;
    props["shaderballReference"] = mOptions.shaderballReference;
    props["useMirrorNEE"] = mOptions.useMirrorNEE;
    props["shaderballSize"] = mOptions.shaderballSize;
    props["shaderballEnvScale"] = mOptions.shaderballEnvScale;
    props["sunriseSky"] = mOptions.sunriseSky;
    props["sdfSunDirection"] = mOptions.sdfSunDirection;
    props["sdfProbeDirection"] = mOptions.sdfProbeDirection;
    props["sdfSunIrradiance"] = mOptions.sdfSunIrradiance;
    props["sdfSunSkyScale"] = mOptions.sdfSunSkyScale;
    props["sdfUseSceneEnvMap"] = mOptions.sdfUseSceneEnvMap;
    props["useNEE"] = mOptions.useNEE;
    props["useMIS"] = mOptions.useMIS;
    props["importanceSampleEnv"] = mOptions.importanceSampleEnv;
    props["sdfGroundEnabled"] = mOptions.sdfGroundEnabled;
    props["sdfGroundAlbedo"] = mOptions.sdfGroundAlbedo;
    props["sdfGroundHalfExtent"] = mOptions.sdfGroundHalfExtent;
    props["sdfMaterialMode"] = mOptions.sdfMaterialMode;
    props["sdfBSDF"] = mOptions.sdfBSDF;
    props["sdfFixedAlbedo"] = mOptions.sdfFixedAlbedo;
    props["sdfFrostbiteDiffuse"] = mOptions.sdfFrostbiteDiffuse;
    props["sdfRoughness"] = mOptions.sdfRoughness;
    props["sdfMetallic"] = mOptions.sdfMetallic;
    props["sdfPrimaryRM"] = mOptions.sdfPrimaryRM;
    props["sdfDirectOnly"] = mOptions.sdfDirectOnly;
    props["sdfPrimaryAlbedo"] = mOptions.sdfPrimaryAlbedo;
    props["sdfPrimaryDistance"] = mOptions.sdfPrimaryDistance;
    props["sdfPrimaryNormals"] = mOptions.sdfPrimaryNormals;
    props["meshFile"] = mOptions.meshFile;
    props["mountainGPISFile"] = mOptions.mountainGPISFile;
    props["mountainLOD"] = mOptions.mountainLOD;
    props["mountainPrimaryNormals"] = mOptions.mountainPrimaryNormals;
    props["cloudLODFile"] = mOptions.cloudLODFile;
    props["cloudLOD"] = mOptions.cloudLOD;
    props["cloudPairSpacing"] = mOptions.cloudPairSpacing;
    props["baseColorTexture"] = mOptions.baseColorTexture;
    props["clipmapResolution"] = mOptions.clipmapResolution;
    props["clipmapLevels"] = mOptions.clipmapLevels;
    props["clipmapUpdateBudgetMs"] = mOptions.clipmapUpdateBudgetMs;
    props["gridName"] = mOptions.gridName;
    props["kernelMode"] = mOptions.kernelMode;
    props["correlationLength"] = mOptions.correlationLength;
    props["amplitude"] = mOptions.amplitude;
    props["correlationLengthEnd"] = mOptions.correlationLengthEnd;
    props["amplitudeEnd"] = mOptions.amplitudeEnd;
    props["heightRange"] = mOptions.heightRange;
    props["latticeSpacingInEll"] = mOptions.latticeSpacingInEll;
    props["latticeMode"] = mOptions.latticeMode;
    props["weaveMode"] = mOptions.weaveMode;
    props["weaveDual"] = mOptions.weaveDual;
    props["jointMaterialMode"] = mOptions.jointMaterialMode;
    props["jointRaySpacing"] = mOptions.jointRaySpacing;
    props["jointClipToBounds"] = mOptions.jointClipToBounds;
    props["latticeBaseEll"] = mOptions.latticeBaseEll;
    props["latticePairCapacity"] = mOptions.latticePairCapacity;
    props["latticeKnotSubdivisions"] = mOptions.latticeKnotSubdivisions;
    props["latticeAdaptiveSteps"] = mOptions.latticeAdaptiveSteps;
    props["latticeNodeSigma"] = mOptions.latticeNodeSigma;
    props["sdfShadowAnyHit"] = mOptions.sdfShadowAnyHit;
    props["kernelRadiusInEll"] = mOptions.kernelRadiusInEll;
    props["fieldBlendWidth"] = mOptions.fieldBlendWidth;
    props["fieldBandSigma"] = mOptions.fieldBandSigma;
    props["tabulatedOctree"] = mOptions.tabulatedOctree;
    props["tabulatedOctreeLeafSize"] = mOptions.tabulatedOctreeLeafSize;
    props["tabulatedOctreeSigma"] = mOptions.tabulatedOctreeSigma;
    props["randomLatticePhase"] = mOptions.randomLatticePhase;
    props["densityFirst"] = mOptions.densityFirst;
    props["cloudStationaryLUT"] = mOptions.cloudStationaryLUT;
    props["refineDensityRoots"] = mOptions.refineDensityRoots;
    props["visualizeClipmap"] = mOptions.visualizeClipmap;
    props["surfaceEnabled"] = mOptions.surfaceEnabled;
    props["cloudEnabled"] = mOptions.cloudEnabled;
    props["cloudCenter"] = mOptions.cloudCenter;
    props["cloudRadii"] = mOptions.cloudRadii;
    props["cloudCorrelationLength"] = mOptions.cloudCorrelationLength;
    props["cloudAmplitude"] = mOptions.cloudAmplitude;
    props["cloudMeanOffset"] = mOptions.cloudMeanOffset;
    props["cloudColor"] = mOptions.cloudColor;
    props["cloudDensityFile"] = mOptions.cloudDensityFile;
    props["cloudDensityGrid"] = mOptions.cloudDensityGrid;
    props["densityUseClipmap"] = mOptions.densityUseClipmap;
    props["densityClipmapResolution"] = mOptions.densityClipmapResolution;
    props["densityClipmapLevels"] = mOptions.densityClipmapLevels;
    props["cloudExtinctionScale"] = mOptions.cloudExtinctionScale;
    props["cloudDensityWorldScale"] = mOptions.cloudDensityWorldScale;
    props["cloudDensityTranslation"] = mOptions.cloudDensityTranslation;
    props["useRussianRoulette"] = mOptions.useRussianRoulette;
    props["russianRouletteStartBounce"] = mOptions.russianRouletteStartBounce;
    props["seed"] = mOptions.seed;
    return props;
}

RenderPassReflection LatticeGPISPass::reflect(const CompileData& compileData)
{
    RenderPassReflection r;
    r.addOutput("color", "Linear HDR radiance")
        .texture2D()
        .format(ResourceFormat::RGBA32Float)
        .bindFlags(ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
    const auto guide = [&](const char* name, const char* description, ResourceFormat format)
    {
        r.addOutput(name, description)
            .flags(RenderPassReflection::Field::Flags::Optional).texture2D().format(format)
            .bindFlags(ResourceBindFlags::UnorderedAccess | ResourceBindFlags::ShaderResource);
    };
    guide("normalDepth", "First-hit world normal and ray distance including ground, -1 on miss", ResourceFormat::RGBA32Float);
    guide("traversalStats", "Visited cells, convolutions, skipped 2-step and 4-step intervals", ResourceFormat::RGBA32Uint);
    guide("nodeStats", "Node tests, jumps, crossed axis planes, jumps within birth support", ResourceFormat::RGBA32Uint);
    guide("albedoRoughness", "First-hit linear albedo and roughness", ResourceFormat::RGBA32Float);
    guide("hitInfo", "GPIS hit, cloud weight, metallic, diagnostic view flag", ResourceFormat::RGBA16Float);
    guide("visibilityPair", "Primary hit, front-facing sun visibility A, probe visibility B, A * B", ResourceFormat::RGBA32Float);
    guide("cosinePair", "Visible cosines A and B, unoccluded cosines A and B", ResourceFormat::RGBA32Float);
    guide("statDepth0", "First-event probabilities in depth bins 0-3", ResourceFormat::RGBA16Float);
    guide("statDepth1", "First-event probabilities in depth bins 4-7", ResourceFormat::RGBA16Float);
    guide("statNormal", "Conditional mean normal and log key light response", ResourceFormat::RGBA16Float);
    guide("statDiag", "Conditional normal second moments xx, yy, zz and ground probability", ResourceFormat::RGBA16Float);
    guide("statCross", "Conditional normal second moments xy, xz, yz and sky probability", ResourceFormat::RGBA16Float);
    return r;
}

void LatticeGPISPass::compile(RenderContext* context, const CompileData& compileData)
{
    mpCamera->setAspectRatio(float(compileData.defaultTexDims.x) / float(compileData.defaultTexDims.y));
    // Re-specialize for the optional guides connected in this graph.
    mpTrace = nullptr;
    mReset = true;
}

void LatticeGPISPass::setScene(RenderContext* context, const ref<Scene>& scene)
{
    mpScene = scene;
    mController.resetInputState();
    mReset = true;
}

bool LatticeGPISPass::onMouseEvent(const MouseEvent& event)
{
    return !mpScene && mController.onMouseEvent(event);
}

bool LatticeGPISPass::onKeyEvent(const KeyboardEvent& event)
{
    return !mpScene && mController.onKeyEvent(event);
}

AABB LatticeGPISPass::getFieldBounds() const
{
    if (mpFixedVolume) return mpFixedVolume->bounds();
    return mpClipmap ? mpClipmap->getBounds() : mpField->getBounds();
}

void LatticeGPISPass::frameField()
{
    AABB bounds = mpMesh && !mOptions.usesUnifiedField() ? mpMesh->getBounds() : getFieldBounds();
    if (mOptions.cloudEnabled && !mOptions.usesUnifiedField())
    {
        const AABB cloudBounds = mOptions.cloudBounds(mpDensityClipmap.get());
        if (mOptions.surfaceEnabled) bounds.include(cloudBounds);
        else bounds = cloudBounds;
    }
    const auto& camera = mpCamera->getData();
    const float halfExtent = std::min(length(camera.cameraU), length(camera.cameraV)) / length(camera.cameraW);
    const float distance = bounds.radius() * std::sqrt(1.f + halfExtent * halfExtent) / halfExtent;
    mpCamera->setPosition(bounds.center() - normalize(camera.cameraW) * distance);
    mpCamera->setTarget(bounds.center());
    mReset = true;
}

void LatticeGPISPass::execute(RenderContext* context, const RenderData& renderData)
{
    if (!mpScene)
    {
        // Scale navigation to the distance from the mesh so fine detail remains approachable on large models.
        if (mpMesh && (mReset || any(mpCamera->getPosition() != mSpeedSamplePosition)))
        {
            mSpeedSamplePosition = mpCamera->getPosition();
            const float distance = std::abs(mpMesh->signedDistance(mSpeedSamplePosition));
            const float width = mpFixedVolume ? mpFixedVolume->voxelSize() : mpClipmap->getFinestSpacing();
            mController.setCameraSpeed(std::max(2.f * width, distance));
        }
        else if (!mpMesh)
            mController.setCameraSpeed(1.f);
        mReset |= mController.update();
    }
    const auto& camera = (mpScene ? mpScene->getCamera() : mpCamera)->getData();
    auto output = renderData.getTexture("color");
    const auto normalDepth = renderData.getTexture("normalDepth");
    const auto traversalStats = renderData.getTexture("traversalStats");
    const auto nodeStats = renderData.getTexture("nodeStats");
    const auto albedoRoughness = renderData.getTexture("albedoRoughness");
    const auto hitInfo = renderData.getTexture("hitInfo");
    const auto visibilityPair = renderData.getTexture("visibilityPair");
    const auto cosinePair = renderData.getTexture("cosinePair");
    uint2 dims(output->getWidth(), output->getHeight());
    if (mpSdfLevel && mOptions.sdfLOD == SdfLOD::Auto)
    {
        // Bound the front-facing pixel footprint at the nearest depth of the whole asset.
        const AABB bounds = mpField->getBounds();
        const float3 forward = normalize(camera.cameraW);
        const float nearDepth = dot(bounds.center() - camera.posW, forward) - 0.5f * dot(bounds.extent(), abs(forward));
        const float pixelWidth = std::max(0.f, nearDepth) * 2.f / length(camera.cameraW) *
            std::min(length(camera.cameraU) / dims.x, length(camera.cameraV) / dims.y);
        const bool coarse = pixelWidth >= mpField->coarseSpacing();
        if (coarse != mCoarseSdf)
        {
            const auto* next = mpField->level(mpDevice, coarse);
            auto material = mOptions.sdfMaterialMode == SdfMaterialMode::Legacy ? nullptr : mpField->material(mpDevice, coarse);
            if (next->hasSpatialFit() != mpSdfLevel->hasSpatialFit() ||
                next->hasSignedPhase() != mpSdfLevel->hasSignedPhase() ||
                next->hasKernelPair() != mpSdfLevel->hasKernelPair() ||
                next->hasMixture() != mpSdfLevel->hasMixture() ||
                next->hasMultiscaleACF() != mpSdfLevel->hasMultiscaleACF() ||
                next->hasGradientMoments() != mpSdfLevel->hasGradientMoments())
                mpTrace = nullptr;
            mpSdfLevel = next;
            mpSdfMaterial = std::move(material);
            mCoarseSdf = coarse;
            mReset = true;
        }
    }
    if (mpClipmap && (mOptions.surfaceEnabled || mOptions.usesUnifiedField()))
    {
        const bool unified = mOptions.usesUnifiedField();
        const bool layoutChanged = mpClipmap->update(context, camera.posW, unified ? mOptions.clipmapUpdateBudgetMs : 0.f,
                                                     unified ? mOptions.activeBandSigma() : 0.f);
        if (unified && layoutChanged) mReset = true;
    }
    if (mOptions.usesDensityShader())
        mpDensityClipmap->update(context, (camera.posW - mOptions.cloudDensityTranslation) / mOptions.cloudDensityWorldScale);
    // Sun visibility follows a single conditioned flight from each diffuse hit.
    const auto* native = mpSdfLevel ? mpSdfLevel : mpFixedVolume.get();
    const bool bakedCloud = mOptions.usesBakedCloud();
    const bool unifiedTerrain = mpClipmap && mpBaseColor && mOptions.usesUnifiedField() && !mOptions.showsClipmapVoxels();
    const bool tabulated = mpField && mpField->tabulated();
    const bool clipField = mpClipmap && mOptions.usesUnifiedField() && !mOptions.showsClipmapVoxels();
    const bool nodeBounds = (tabulated && mOptions.usesTabulatedNodeBounds()) || (clipField && mOptions.usesClipNodeBounds());
    FALCOR_CHECK((!traversalStats && !nodeStats) || (tabulated && !mOptions.latticeMode) || clipField,
                 "Traversal counters require a single-level tabulated GPIS or a unified clipmap.");
    const bool shaderball = tabulated && mOptions.shaderballReference;
    const bool useSun = !shaderball && mOptions.sdfSunEnabled &&
                        (tabulated || unifiedTerrain || bakedCloud || (mpSdfLevel && mpSdfMaterial && !mOptions.usesDualFieldShader()));
    const bool useSky = !shaderball && !useSun && (mpSdfLevel || tabulated) && mOptions.sdfSkyLighting;
    const bool useGround = (useSun || useSky || shaderball) && (mpSdfLevel || tabulated) && mOptions.sdfGroundEnabled;
    FALCOR_CHECK(bool(visibilityPair) == bool(cosinePair), "Connect visibilityPair and cosinePair together.");
    if (visibilityPair)
    {
        FALCOR_CHECK(useSun && mpSdfLevel && mpSdfMaterial && !mOptions.sdfPrimaryAlbedo && !mOptions.sdfPrimaryRM &&
                     !mOptions.sdfPrimaryNormals && !mOptions.sdfPrimaryDistance,
                     "Visibility probes require shaded, sunlit mesh SDF rendering.");
        FALCOR_CHECK(std::isfinite(length(mOptions.sdfProbeDirection)) && length(mOptions.sdfProbeDirection) > 1.e-6f,
                     "sdfProbeDirection must be a finite, nonzero direction.");
    }
    const bool useSceneEnvMap = (useSun || useSky) && (mpSdfLevel || tabulated) &&
                                mOptions.sdfUseSceneEnvMap && mpScene && mpScene->getEnvMap();
    const bool diagnostic = mOptions.sdfPrimaryAlbedo || mOptions.sdfPrimaryDistance || mOptions.sdfPrimaryNormals ||
                            ((mpSdfMaterial || tabulated) && (mOptions.sdfPrimaryRM || (useSun && mOptions.sdfDirectOnly)));
    // Weave and joint materials also depend on individual component gradients.
    // Their conditional albedo is not determined by the total gradient alone.
    const bool mirrorNEE = shaderball && mOptions.useMirrorNEE && !mpField->tabulated()->hasWeave() &&
                           !mpField->tabulated()->hasJointGrid();
    const bool useNEE = mOptions.useNEE && !diagnostic && (!shaderball || useGround || mirrorNEE) &&
                        (tabulated || unifiedTerrain || bakedCloud ||
                         (mpSdfLevel && mpSdfMaterial && !mOptions.usesDualFieldShader()));
    const bool importance = useNEE && useSceneEnvMap && mOptions.importanceSampleEnv;
    if (useSceneEnvMap != mUsingSceneEnvMap || useNEE != mUsingNEE || importance != bool(mpEnvironment))
    {
        mUsingSceneEnvMap = useSceneEnvMap;
        mUsingNEE = useNEE;
        mpTrace = nullptr;
        mReset = true;
    }
    if (!importance) mpEnvironment.reset();
    else if (!mpEnvironment || mpEnvironment->getEnvMap() != mpScene->getEnvMap())
    {
        mpEnvironment = std::make_unique<EnvMapSampler>(mpDevice, mpScene->getEnvMap());
        mReset = true;
    }
    if (!mpTrace)
    {
        mpStatistics = nullptr;
        size_t statCount = 0;
        for (const char* name : kStatOutputs)
            if (renderData.getTexture(name)) ++statCount;
        FALCOR_CHECK(!statCount || (tabulated && statCount == std::size(kStatOutputs)),
                     "Statistical guides require a tabulated .gpis field and all five stat outputs.");
        DefineList defines;
        if (normalDepth) defines.add("GPIS_WRITE_NORMAL_DEPTH", "1");
        if (traversalStats) defines.add("GPIS_TRAVERSAL_STATS", "1");
        if (nodeStats) defines.add("GPIS_NODE_STATS", "1");
        if (nodeBounds) defines.add("GPIS_ADAPTIVE_NODES", "1");
        if (albedoRoughness) defines.add("GPIS_WRITE_ALBEDO_ROUGHNESS", "1");
        if (hitInfo) defines.add("GPIS_WRITE_HIT_INFO", "1");
        if (visibilityPair) defines.add("GPIS_VISIBILITY_PAIR", "1");
        if (mpClipmap || native || tabulated) defines.add("GPIS_MESH_CLIPMAP", "1");
        if (tabulated)
        {
            defines.add("GPIS_TABULATED", "1");
            if (mpField->tabulated()->hasWeave()) defines.add("GPIS_WEAVE", "1");
            if (mpField->tabulated()->hasJointGrid())
            {
                defines.add("GPIS_JOINT", "1");
                if (mOptions.jointClipToBounds) defines.add("GPIS_JOINT_CLIP", "1");
                defines.add("GPIS_MULTISCALE_ACF", "1");
                defines.add("GPIS_GRADIENT_MOMENTS", "1");
            }
            defines.add("GPIS_LATTICE_MODE", std::to_string(mOptions.latticeMode));
            if (mpAdaptiveKernels) defines.add("GPIS_ADAPTIVE_STEPS", std::to_string(mOptions.latticeAdaptiveSteps));
            if (mActiveKnotSubdivisions)
            {
                defines.add("GPIS_KNOT_SUBDIVISIONS", std::to_string(mActiveKnotSubdivisions));
                if (mpField->tabulated()->hasLinearProfiles()) defines.add("GPIS_LINEAR_PROFILES", "1");
            }
            if ((useSun || useNEE) && mOptions.sdfShadowAnyHit) defines.add("GPIS_SHADOW_ANY_HIT", "1");
        }
        if (mOptions.usesBakedMountain()) defines.add("GPIS_BAKED_MOUNTAIN", "1");
        if (bakedCloud) defines.add("GPIS_BAKED_CLOUD", "1");
        if (bakedCloud && native->isFixedCloudGrid())
        {
            defines.add("GPIS_FIXED_CLOUD_GRID", "1");
            if (native->hasCloudPair())
            {
                defines.add("GPIS_FIXED_CLOUD_PAIR", "1");
                defines.add("GPIS_CLOUD_PAIR_SPACING", std::to_string(mOptions.cloudPairSpacing));
                defines.add("GPIS_MULTISCALE_ACF", "1");
            }
        }
        if (mpSdfLevel || tabulated) defines.add("GPIS_SDF_LOD", "1");
        if (shaderball) defines.add("GPIS_SHADERBALL_REFERENCE", "1");
        else if (useSun) defines.add("GPIS_SDF_SUN", "1");
        else if (useSky) defines.add("GPIS_SDF_SKY", "1");
        if (useNEE) defines.add("GPIS_NEE", "1");
        if (useNEE && mirrorNEE) defines.add("GPIS_MIRROR_NEE", "1");
        if (importance) defines.add("GPIS_ENV_IMPORTANCE", "1");
        if (useGround) defines.add("GPIS_SDF_GROUND", "1");
        if (useSceneEnvMap) defines.add("GPIS_SDF_SCENE_ENV", "1");
        if (useSun && (unifiedTerrain || (bakedCloud && native->isFixedCloudGrid())) && mOptions.sunriseSky)
            defines.add("GPIS_SUNRISE_SKY", "1");
        if (native && native->hasSpatialFit()) defines.add("GPIS_SPATIAL_FIT", "1");
        if (native && native->hasSignedPhase()) defines.add("GPIS_SIGNED_PHASE", "1");
        if (native && native->hasGradientMoments()) defines.add("GPIS_GRADIENT_MOMENTS", "1");
        if (mOptions.sdfTransverseMode) defines.add("GPIS_TRANSVERSE_MODE", std::to_string(mOptions.sdfTransverseMode));
        if (mLocalChannels) defines.add("GPIS_LOCAL_CHANNELS", std::to_string(mLocalChannels));
        if (native && native->hasMixture()) defines.add("GPIS_MIXTURE", "1");
        if (native && native->hasMultiscaleACF() && mOptions.sdfDirectionalKernel && mOptions.multiscaleACF)
        {
            defines.add("GPIS_MULTISCALE_ACF", "1");
            if (native->hasKernelPair()) defines.add("GPIS_KERNEL_PAIR", "1");
        }
        if (mpSdfMaterial || tabulated) defines.add("GPIS_BAKED_MATERIAL", "1");
        if (mOptions.usesUnifiedField() || mpSdfLevel || tabulated)
        {
            defines.add("GPIS_UNIFIED_FIELD", "1");
            defines.add("GPIS_LATTICE_PAIR_CAPACITY", std::to_string(mOptions.latticePairCapacity));
        }
        if (mpClipmap && mOptions.usesUnifiedField() && mOptions.randomLatticePhase)
            defines.add("GPIS_RANDOM_LATTICE_PHASE", "1");
        if (mOptions.decodesDensity()) defines.add("GPIS_DENSITY_FIRST", "1");
        if (mOptions.decodesDensity() && mOptions.cloudStationaryLUT) defines.add("GPIS_CLOUD_STATIONARY_LUT", "1");
        if (mOptions.decodesDensity() && mOptions.refineDensityRoots) defines.add("GPIS_REFINE_DENSITY_ROOTS", "1");
        if (mOptions.showsClipmapVoxels()) defines.add("GPIS_VISUALIZE_CLIPMAP", "1");
        else if (mpBaseColor) defines.add("GPIS_TEXTURED_MESH", "1");
        if (mOptions.usesDualFieldShader()) defines.add("GPIS_SECOND_FIELD", "1");
        if (mOptions.usesDensityShader()) defines.add("GPIS_DENSITY_CLIPMAP", "1");
        mpTrace = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/LatticeGPIS.cs.slang", "main", defines);
        if (statCount)
        {
            defines.add("GPIS_STATISTICAL_GUIDES", "1");
            mpStatistics = ComputePass::create(mpDevice, "RenderPasses/LatticeGPIS/LatticeGPIS.cs.slang", "statisticalGuides", defines);
        }
    }
    // These graph outputs persist between frames. Recompilation (including a
    // resize), edits to the field/lighting and camera changes invalidate them.
    if (mpStatistics && (mReset || any(camera.posW != mStatEye) || any(camera.cameraU != mStatU) ||
                         any(camera.cameraV != mStatV) || any(camera.cameraW != mStatW)))
    {
        FALCOR_PROFILE(context, "StatisticalGuides");
        auto vars = mpStatistics->getRootVar();
        mpField->bind(vars["gField"]);
        auto params = vars["CB"];
        params["gCameraPosition"] = camera.posW;
        params["gCameraU"] = camera.cameraU;
        params["gCameraV"] = camera.cameraV;
        params["gCameraW"] = camera.cameraW;
        params["gFrameDim"] = dims;
        params["gFieldBandSigma"] = mOptions.tabulatedOctree ? mOptions.tabulatedOctreeSigma : 0.f;
        if (useGround) params["gGroundHalfExtent"] = mOptions.sdfGroundHalfExtent;
        if (useSun) params["gSunDirection"] = normalize(mOptions.sdfSunDirection);
        for (const char* name : kStatOutputs) vars[name] = renderData.getTexture(name);
        mpStatistics->execute(context, uint3(dims, 1));
        mStatEye = camera.posW;
        mStatU = camera.cameraU;
        mStatV = camera.cameraV;
        mStatW = camera.cameraW;
    }
    if (mReset)
    {
        auto& dict = renderData.getDictionary();
        auto flags = dict.getValue(kRenderPassRefreshFlags, RenderPassRefreshFlags::None);
        dict[kRenderPassRefreshFlags] = flags | RenderPassRefreshFlags::RenderOptionsChanged;
        mFrameIndex = 0;
        mReset = false;
    }

    auto root = mpTrace->getRootVar();
    if (mpAdaptiveKernels) root["gAdaptiveKernels"] = mpAdaptiveKernels;
    if (nodeBounds)
    {
        if (tabulated) mpField->tabulated()->bindNodeBounds(root);
        else
        {
            const float spacing = mOptions.latticeSpacingInEll * std::min(mOptions.correlationLength, mOptions.cloudCorrelationLength);
            mpClipmap->bindNodeBounds(context, root, spacing, mOptions.kernelRadiusInEll);
        }
        root["gNodeSigma"] = mOptions.latticeNodeSigma;
    }
    if (traversalStats) root["gTraversalStats"] = traversalStats;
    if (nodeStats) root["gNodeStats"] = nodeStats;
    if (mpTransverseLookup)
    {
        root["gTransverseLookup"] = mpTransverseLookup;
        root["gTransverseAxes"] = mpTransverseAxes;
    }
    if (mpLocalLookup)
    {
        root["gLocalLookup"] = mpLocalLookup;
        root["gLocalRates"] = mpLocalRates;
    }
    auto cb = root["CB"];
    cb["gCameraPosition"] = camera.posW;
    cb["gCameraU"] = camera.cameraU;
    cb["gCameraV"] = camera.cameraV;
    cb["gCameraW"] = camera.cameraW;

    cb["gFrameDim"] = dims;
    cb["gSeed"] = mOptions.seed + mFrameIndex;
    cb["gUseRussianRoulette"] = uint32_t(mOptions.useRussianRoulette);
    cb["gRussianRouletteStartBounce"] = mOptions.russianRouletteStartBounce;
    cb["gSdfPrimaryAlbedo"] = uint32_t(mOptions.sdfPrimaryAlbedo || mOptions.sdfPrimaryDistance || mOptions.sdfPrimaryNormals ||
                                      ((mpSdfMaterial || tabulated) && mOptions.sdfPrimaryRM));
    cb["gSdfPrimaryDistance"] = uint32_t(mOptions.sdfPrimaryDistance);
    if (useSun)
    {
        cb["gSunDirection"] = normalize(mOptions.sdfSunDirection);
        cb["gSunIrradiance"] = mOptions.sdfSunIrradiance;
    }
    if (useSun || useSceneEnvMap) cb["gSunSkyScale"] = mOptions.sdfSunSkyScale;
    if (useNEE) cb["gUseMIS"] = uint32_t(mOptions.useMIS);
    if (shaderball)
    {
        cb["gShaderballSize"] = mOptions.shaderballSize;
        cb["gShaderballEnvScale"] = mOptions.shaderballEnvScale;
    }
    if (importance) mpEnvironment->bindShaderData(root["gImportance"]);
    if (useGround)
    {
        cb["gGroundAlbedo"] = mOptions.sdfGroundAlbedo;
        cb["gGroundHalfExtent"] = mOptions.sdfGroundHalfExtent;
    }
    if (useSceneEnvMap) mpScene->getEnvMap()->bindShaderData(root["gSceneEnvMap"]);
    if (mpSdfMaterial || tabulated)
    {
        cb["gSdfCoupled"] = uint32_t(tabulated ? mOptions.sdfBSDF != SdfBSDF::GGXFixed : mOptions.sdfMaterialMode != SdfMaterialMode::Mean);
        const auto mode = mOptions.sdfMaterialMode;
        const auto bsdf = mOptions.sdfBSDF;
        cb["gSdfUseBSDF"] = uint32_t(bsdf == SdfBSDF::Auto ? (tabulated || mpSdfMaterial->hasPBR()) : bsdf != SdfBSDF::Lambert);
        cb["gSdfRoughness"] = mOptions.sdfRoughness;
        cb["gSdfFixedAlbedo"] = mOptions.sdfFixedAlbedo;
        cb["gSdfFrostbiteDiffuse"] = uint32_t(mOptions.sdfFrostbiteDiffuse);
        cb["gSdfMetallic"] = mOptions.sdfMetallic;
        cb["gSdfPrimaryRM"] = uint32_t(mOptions.sdfPrimaryRM);
        cb["gSdfDirectOnly"] = uint32_t(mOptions.sdfDirectOnly && useSun);
        if (mpSdfMaterial)
            mpSdfMaterial->bind(root["gSdfMaterial"], mode == SdfMaterialMode::Auto || mode == SdfMaterialMode::Stochastic,
                                bsdf != SdfBSDF::GGXFixed);
    }
    cb["gKernelMode"] = uint32_t(mOptions.kernelMode);
    cb["gCorrelationLength"] = mOptions.correlationLength;
    cb["gCorrelationLengthEnd"] = mOptions.correlationLengthEnd;
    cb["gAmplitude"] = mOptions.amplitude;
    cb["gAmplitudeEnd"] = mOptions.amplitudeEnd;
    cb["gHeightRange"] = mOptions.heightRange;
    cb["gLatticeSpacingInEll"] = mOptions.latticeSpacingInEll;
    cb["gKernelRadiusInEll"] = native ? native->kernelRadiusInEll() : mOptions.kernelRadiusInEll;
    if (native)
        cb["gBakedLatticeSpacing"] = bakedCloud ? mOptions.latticeSpacingInEll * native->minEll() : native->latticeSpacing();
    cb["gPrimaryNormals"] = uint32_t(mOptions.sdfPrimaryNormals || (mOptions.usesBakedMountain() && mOptions.mountainPrimaryNormals));
    if (tabulated) cb["gFieldBandSigma"] = mOptions.tabulatedOctree ? mOptions.tabulatedOctreeSigma : 0.f;
    else if (mOptions.usesUnifiedField() || mpSdfLevel) cb["gFieldBandSigma"] = mpSdfLevel ? 0.f : mOptions.activeBandSigma();
    if (mOptions.decodesDensity())
    {
        if (!mpDensityMeanTable) mpDensityMeanTable = UnifiedGPISField::createMeanTable(mpDevice, mOptions.cloudStationaryLUT);
        root["gDensityMeanTable"] = mpDensityMeanTable;
        root["gTerrainProfile"] = float4(mOptions.amplitude, mOptions.correlationLength, mOptions.fieldBlendWidth,
                                         mOptions.surfaceEnabled ? 1.f : 0.f);
        const float scale = float(2.5066282746310005 * mOptions.cloudCorrelationLength * mOptions.cloudExtinctionScale);
        root["gFogProfile"] = float3(mOptions.cloudAmplitude, mOptions.cloudCorrelationLength, scale);
    }
    cb["gStationaryRadius"] = mStationaryRadius;
    cb["gStationaryInvVariance"] = mStationaryInvVariance;
    if (mOptions.usesDualFieldShader())
    {
        cb["gSurfaceEnabled"] = uint32_t(mOptions.surfaceEnabled);
        cb["gCloudEnabled"] = uint32_t(mOptions.cloudEnabled);
        cb["gCloudCenter"] = mOptions.cloudCenter;
        cb["gCloudRadii"] = mOptions.cloudRadii;
        cb["gCloudAmplitude"] = mOptions.cloudAmplitude;
        cb["gCloudMeanOffset"] = mOptions.cloudMeanOffset;
    }
    if (mOptions.usesDualFieldShader() || mOptions.usesUnifiedField())
    {
        cb["gCloudCorrelationLength"] = mOptions.cloudCorrelationLength;
        cb["gCloudColor"] = mOptions.cloudColor;
    }
    if (mOptions.usesDensityShader())
    {
        cb["gDensityExtinctionScale"] = mOptions.cloudExtinctionScale;
        cb["gDensityTranslation"] = mOptions.cloudDensityTranslation;
        cb["gDensityWorldScale"] = mOptions.cloudDensityWorldScale;
        mpDensityClipmap->bind(root["gDensity"]);
    }
    if (mOptions.latticeMode) cb["gLatticeBaseEll"] = mOptions.latticeBaseEll;
    if ((!mOptions.usesUnifiedField() && !mpSdfLevel && !tabulated) || mOptions.latticeMode)
        root["gStationaryWeights"] = mpStationaryWeights;
    if (native) native->bind(root["gField"], mpSdfLevel && mOptions.sdfLOD == SdfLOD::MeanOnly,
                             bakedCloud || mOptions.sdfDirectionalKernel, mOptions.multiscaleACF);
    else if (mpClipmap) mpClipmap->bind(root["gField"]);
    else mpField->bind(root["gField"]);
    if (tabulated && mpField->tabulated()->hasWeave())
        mpField->tabulated()->bindWeave(root, mOptions.weaveMode, mOptions.weaveDual);
    if (tabulated && mpField->tabulated()->hasJointGrid())
    {
        mpField->tabulated()->bindJoint(root, mOptions.jointMaterialMode);
        mpField->tabulated()->bindJointSpacing(root, mOptions.jointRaySpacing);
    }
    if (mpClipmap && mOptions.usesUnifiedField())
        root["gField"]["octreeMaxLength"] = std::max(mOptions.correlationLength, mOptions.cloudCorrelationLength);
    if (mpBaseColor && !mOptions.showsClipmapVoxels())
    {
        mSurfaceUV.bind(root);
        root["gMeshBaseColor"] = mpBaseColor;
        root["gMeshSampler"] = mpMeshSampler;
    }
    root["gOutput"] = output;
    if (normalDepth) root["gNormalDepth"] = normalDepth;
    if (albedoRoughness) root["gAlbedoRoughness"] = albedoRoughness;
    if (hitInfo) root["gHitInfo"] = hitInfo;
    if (visibilityPair)
    {
        root["gVisibilityPair"] = visibilityPair;
        root["gCosinePair"] = cosinePair;
        cb["gProbeDirection"] = normalize(mOptions.sdfProbeDirection);
    }
    mpTrace->execute(context, uint3(dims, 1));
    ++mFrameIndex;
}

void LatticeGPISPass::renderUI(Gui::Widgets& widget)
{
    auto editPairCapacity = [&](Options& options)
    {
        static const Gui::DropdownList capacities = {{16, "16"}, {32, "32"}, {64, "64"}};
        bool changed = widget.dropdown("Lattice cache (pairs)", capacities, options.latticePairCapacity);
        widget.tooltip("Gaussian pairs cached per ray. Multiscale ACF caches up to 32 pairs per component. Wider supports use full evaluation.");
        return changed;
    };
    auto editNodeMargin = [&](Options& options)
    {
        bool enabled = options.latticeNodeSigma > 0.f;
        bool changed = widget.checkbox("Cross-voxel node jumps", enabled);
        if (changed) options.latticeNodeSigma = enabled ? 6.f : 0.f;
        widget.tooltip("Use local octree bounds to skip multiple voxels. A statistical test, independent of the octree band.");
        if (enabled) changed |= widget.var("Node margin (sigma)", options.latticeNodeSigma, 1.f, 32.f, .25f);
        return changed;
    };
    auto editBSDF = [&](Options& options)
    {
        bool changed = widget.dropdown("Surface BSDF", options.sdfBSDF);
        if (options.sdfBSDF != SdfBSDF::Lambert)
            changed |= widget.checkbox("Frostbite diffuse", options.sdfFrostbiteDiffuse);
        bool fixed = options.sdfFixedAlbedo.x >= 0.f;
        if (widget.checkbox("Override albedo", fixed))
        {
            options.sdfFixedAlbedo = float3(fixed ? .5f : -1.f);
            changed = true;
        }
        if (fixed) changed |= widget.rgbColor("Fixed albedo", options.sdfFixedAlbedo);
        return changed;
    };
    auto editSun = [&](Options& options)
    {
        bool changed = widget.checkbox("Directional sunlight", options.sdfSunEnabled);
        changed |= widget.checkbox("Environment and area light NEE", options.useNEE);
        widget.tooltip("Sample continuous lights explicitly. A directional sun is always evaluated separately.");
        if (options.useNEE)
        {
            changed |= widget.checkbox("Light and BSDF MIS", options.useMIS);
            if (options.sdfUseSceneEnvMap)
                changed |= widget.checkbox("Importance sample HDR environment", options.importanceSampleEnv);
        }
        if (options.sdfSunEnabled)
        {
            changed |= widget.var("Towards sun", options.sdfSunDirection, -1.f, 1.f, .01f);
            changed |= widget.var("Sun irradiance", options.sdfSunIrradiance, 0.f, 100.f, .05f);
        }
        if (options.sdfSunEnabled || (options.sdfSkyLighting && options.sdfUseSceneEnvMap))
            changed |= widget.var("Sky fill", options.sdfSunSkyScale, 0.f, 10.f, .01f);
        return changed;
    };
    if (mpFixedVolume)
    {
        auto options = mOptions;
        bool changed = false;
        if (options.usesBakedCloud())
        {
            widget.text(options.cloudLODFile.filename().string());
            if (mpFixedVolume->isFixedCloudGrid())
            {
                widget.text(mpFixedVolume->hasCloudPair() ? "Fixed two-scale cloud" : "Fixed single-scale cloud");
                if (mpFixedVolume->hasCloudPair())
                {
                    static const Gui::DropdownList spacingModes = {
                        {0, "Shared spacing"}, {1, "Separate spacing"}, {2, "Separate + long knot cache"}};
                    changed |= widget.dropdown("Cloud lattices", spacingModes, options.cloudPairSpacing);
                    widget.tooltip("Separate scales the spacing by each length. The cache interpolates unit long noise before applying the local mixing angle.");
                }
                changed |= widget.var("Cloud band (sigma)", options.fieldBandSigma, 0.f, 8.f, .25f);
            }
            else changed |= widget.dropdown("Cloud LOD", options.cloudLOD);
            bool separate = mpFixedVolume->hasCloudPair() && options.cloudPairSpacing != 0;
            changed |= widget.var(separate ? "Noise spacing / each ell" : "Noise spacing / min ell",
                                  options.latticeSpacingInEll, .1f, 2.5f, .05f);
            widget.tooltip("Changing the lattice does not refit transmission.");
            changed |= widget.rgbColor("Albedo", options.cloudColor);
            changed |= editSun(options);
            changed |= widget.checkbox("Primary albedo and depth", options.sdfPrimaryDistance);
        }
        else
        {
            widget.text(options.mountainGPISFile.filename().string());
            changed |= widget.dropdown("Mountain LOD", options.mountainLOD);
            changed |= widget.checkbox("Primary hit normals and depth", options.mountainPrimaryNormals);
            widget.tooltip("RGB stores the unit world normal facing the incoming ray. Alpha stores the hit distance in world units, or -1 for a miss.");
        }
        changed |= editPairCapacity(options);
        changed |= widget.var("Seed", options.seed);
        if (changed)
        {
            try { setOptions(std::move(options), {}); }
            catch (const std::exception& e) { mError = e.what(); }
        }
        const float spacing = mOptions.usesBakedCloud() ? mOptions.latticeSpacingInEll * mpFixedVolume->minEll() : mpFixedVolume->latticeSpacing();
        widget.text(fmt::format("Voxel width: {:.5g}, noise spacing: {:.5g}", mpFixedVolume->voxelSize(), spacing));
        if (mpFixedVolume->hasCloudPair())
            widget.text(fmt::format("Long spacing: {:.5g}", mOptions.cloudPairSpacing ?
                mOptions.latticeSpacingInEll * mpFixedVolume->maxEll() : spacing));
        if (!mError.empty()) widget.textWrapped(mError);
        return;
    }
    widget.textbox("Geometry file", mFileInput);
    widget.tooltip("Choose a mesh, an OpenVDB field or a tabulated GPIS scene. Leave empty for the reference shaderball.");
    bool load = widget.button("Browse...");
    if (load)
    {
        std::filesystem::path file;
        load = openFileDialog({{"obj", "Wavefront mesh"}, {"ply", "PLY mesh"}, {"gltf", "glTF mesh"}, {"glb", "Binary glTF mesh"},
                               {"vdb", "OpenVDB field"}, {"gpis", "Tabulated GPIS scene"}}, file);
        if (load) mFileInput = file.string();
    }
    load |= widget.button("Load geometry", true);
    const bool tabulatedInput = hasExtension(mFileInput, "gpis");
    const bool meshInput = !mFileInput.empty() && !hasExtension(mFileInput, "vdb") && !tabulatedInput;
    if (!meshInput && !tabulatedInput) widget.textbox("Grid name", mGridInput);
    if (load)
    {
        Properties props;
        props["meshFile"] = meshInput ? mFileInput : "";
        props["sdfFile"] = meshInput ? "" : mFileInput;
        props["gridName"] = mGridInput;
        try
        {
            setProperties(props);
        }
        catch (const std::exception& e)
        {
            mError = e.what();
        }
    }

    if (mpClipmap)
    {
        widget.textbox("Base-color texture", mTextureInput);
        widget.tooltip("An empty override uses the mesh material's shared base-color map. Relative paths use the mesh folder.");
        bool applyTexture = widget.button("Browse texture...");
        if (applyTexture)
        {
            std::filesystem::path path;
            applyTexture = openFileDialog(Bitmap::getFileDialogFilters(), path);
            if (applyTexture) mTextureInput = path.string();
        }
        applyTexture |= widget.button("Apply texture", true);
        if (applyTexture)
        {
            Properties props;
            props["baseColorTexture"] = mTextureInput;
            try { setProperties(props); }
            catch (const std::exception& e) { mError = e.what(); }
        }
        if (mpBaseColor) widget.text(fmt::format("Using texture: {}", mpBaseColor->getSourcePath().filename().string()));
        uint32_t levels = mOptions.clipmapLevels;
        uint32_t resolution = mOptions.clipmapResolution;
        const Gui::DropdownList resolutions = {{9, "9"}, {17, "17"}, {33, "33"}, {65, "65"}, {129, "129"}};
        bool changed = widget.dropdown("Clipmap nodes per axis", resolutions, resolution);
        changed |= widget.var("Clipmap levels", levels, 1u, 12u);
        if (changed)
        {
            Properties props;
            props["clipmapResolution"] = resolution;
            props["clipmapLevels"] = levels;
            try { setProperties(props); }
            catch (const std::exception& e) { mError = e.what(); }
        }
        const uint32_t active = mpClipmap->getActiveLevelCount();
        widget.text(fmt::format("Active clipmap levels: {} / {}", active, mOptions.clipmapLevels));
        if (mOptions.usesUnifiedField() && mOptions.activeBandSigma() > 0.f)
            widget.text(fmt::format("Octree nodes: {}", mpClipmap->getOctreeNodeCount()));
        if (mOptions.usesUnifiedField() && !active) widget.text("Showing coarse preview");
        if (active || mOptions.usesUnifiedField())
            widget.text(fmt::format("Finest active voxel: {:.5g} world units", mpClipmap->getFinestActiveSpacing()));
        widget.text(fmt::format("Field nodes updated this frame: {}",
                                mOptions.surfaceEnabled || mOptions.usesUnifiedField() ? mpClipmap->getUpdatedVoxelCount() : 0));
    }

    if (!mpScene)
    {
        if (widget.button("Frame SDF")) frameField();
        if (widget.button("Shaderball camera", true))
        {
            mpCamera->setPosition(kReferenceEye);
            mpCamera->setTarget(kReferenceTarget);
            mpCamera->setUpVector(float3(0.f, 1.f, 0.f));
            mReset = true;
        }
    }

    if (mOptions.cloudEnabled) renderDensitySourceUI(widget);
    Options options = mOptions;
    if (mpField && mpField->tabulated())
    {
        bool changed = widget.checkbox("Mirror and square emitter", options.shaderballReference);
        if (options.shaderballReference)
        {
            changed |= widget.var("Emitter side length", options.shaderballSize, .01f, 100.f, .05f);
            changed |= widget.var("Constant environment", options.shaderballEnvScale, 0.f, 10.f, .01f);
            changed |= widget.checkbox("Area light NEE", options.useNEE);
            if (options.useNEE)
            {
                if (!mpField->tabulated()->hasWeave() && !mpField->tabulated()->hasJointGrid())
                    changed |= widget.checkbox("Guide transverse mirror gradients", options.useMirrorNEE);
                changed |= widget.checkbox("Light and reflection MIS", options.useMIS);
            }
        }
        else changed |= editSun(options);
        if (!options.sdfSunEnabled && !options.shaderballReference)
            changed |= widget.checkbox("Sky and distant light", options.sdfSkyLighting);
        changed |= widget.checkbox("Sparse octree", options.tabulatedOctree);
        widget.tooltip("Skip same-sign GPIS regions outside the statistical band. Disable for full cell traversal.");
        if (options.tabulatedOctree)
        {
            static const Gui::DropdownList leaves = {{1, "1 x 1 x 1"}, {4, "4 x 4 x 4"}};
            changed |= widget.dropdown("Minimum leaf", leaves, options.tabulatedOctreeLeafSize);
            const float maxBand = mpField->tabulated()->octreeBandLimit();
            changed |= widget.var("Octree band (sigma)", options.tabulatedOctreeSigma, std::min(1.f, maxBand), maxBand, 0.5f);
            widget.tooltip("Smaller widths can miss more crossings. Changing this value rebuilds the tree.");
            widget.text(fmt::format("Octree words: {}", mpField->tabulated()->octreeNodeCount()));
        }
        if (!options.shaderballReference) changed |= widget.checkbox("Use scene environment", options.sdfUseSceneEnvMap);
        changed |= widget.checkbox("Ground", options.sdfGroundEnabled);
        if (!options.shaderballReference) changed |= editBSDF(options);
        if (!options.shaderballReference && options.sdfBSDF == SdfBSDF::GGXFixed)
        {
            changed |= widget.var("Roughness", options.sdfRoughness, 0.f, 1.f, .01f);
            changed |= widget.var("Metallic", options.sdfMetallic, 0.f, 1.f, .01f);
        }
        changed |= widget.checkbox("Show primary albedo", options.sdfPrimaryAlbedo);
        changed |= widget.checkbox("Primary distance", options.sdfPrimaryDistance);
        changed |= widget.checkbox("Primary normals and depth", options.sdfPrimaryNormals);
        static const Gui::DropdownList modes = {{0, "Single level"}, {1, "Two levels (Tungsten)"}, {2, "Two levels (gradient matched)"}};
        changed |= widget.var("Lattice spacing (in ell)", options.latticeSpacingInEll, .1f, 2.f, .05f);
        if (mpField->tabulated()->hasWeave())
            changed |= TabulatedGPIS::editWeave(widget, options.weaveMode, options.weaveDual);
        else if (mpField->tabulated()->hasJointGrid())
        {
            widget.text("Sparse 3D grid / two spatial kernels");
            changed |= mpField->tabulated()->editJoint(widget, options.jointMaterialMode);
            changed |= widget.checkbox("Directional spacing bound", options.jointRaySpacing);
            widget.tooltip("Scale each fixed lattice by a lower bound on length along the ray. Changes the discrete realization.");
            changed |= editPairCapacity(options);
        }
        else
        {
            changed |= widget.dropdown("Lattice mode", modes, options.latticeMode);
            widget.tooltip("Two independent stationary lattices per ray segment. Gradient matching targets local slope variance.");
            if (options.latticeMode)
            {
                changed |= widget.var("Base ell per object", options.latticeBaseEll, 0.f, std::numeric_limits<float>::max(), .001f);
                widget.tooltip("Reference lengths for the 2.5x scale ladder. Zero uses the object's minimum ell.");
            }
        }
        if (!options.latticeMode && !mpField->tabulated()->hasJointGrid())
        {
            changed |= editPairCapacity(options);
            static const Gui::DropdownList cache = {{0, "Every voxel face"}, {1, "Knot cache"}, {2, "Half-step cache"}};
            changed |= widget.dropdown("Noise evaluation", cache, options.latticeKnotSubdivisions);
            widget.tooltip("Approximate the same single-level noise between knots. Does not change Gaussian source spacing.");
            if (mOptions.latticeKnotSubdivisions && !mActiveKnotSubdivisions)
                widget.text("Using face evaluation for this length profile or spacing.");
            if (!options.latticeKnotSubdivisions)
            {
                static const Gui::DropdownList steps = {{0, "Off"}, {2, "2 intervals"}, {4, "4 intervals (statistical)"}};
                changed |= widget.dropdown("Adaptive intersection", steps, options.latticeAdaptiveSteps);
                widget.tooltip("Skip whole knot intervals within a voxel of constant length. Four-step tests allow a small tail risk.");
                if (mOptions.latticeAdaptiveSteps && !mpAdaptiveKernels)
                    widget.text("No eligible within-cell intervals for this field and spacing.");
                if (options.tabulatedOctree) changed |= editNodeMargin(options);
            }
        }
        if ((options.sdfSunEnabled && !options.shaderballReference) || options.useNEE)
        {
            changed |= widget.checkbox("Any-hit shadow visibility (experimental)", options.sdfShadowAnyHit);
            widget.tooltip("Skip root refinement for occlusion queries. This shader variant can be slower. Leave off for normal use.");
        }
        changed |= widget.checkbox("Russian roulette", options.useRussianRoulette);
        if (changed)
        {
            try { setOptions(std::move(options), {}); }
            catch (const std::exception& e) { mError = e.what(); }
        }
        if (!mError.empty()) widget.textWrapped(mError);
        return;
    }
    bool changed = widget.checkbox("Render surface", options.surfaceEnabled);
    if (mpClipmap && mpBaseColor && options.usesUnifiedField())
    {
        changed |= editSun(options);
        if (options.sdfSunEnabled) changed |= widget.checkbox("Sunrise sky", options.sunriseSky);
    }
    if (mpSdfLevel)
    {
        changed |= widget.dropdown("Baked SDF LOD", options.sdfLOD);
        const bool supportsSun = mpSdfMaterial && !options.usesDualFieldShader();
        if (supportsSun) changed |= editSun(options);
        if (supportsSun && (options.sdfSunEnabled || options.sdfSkyLighting))
        {
            changed |= widget.checkbox("Use scene environment", options.sdfUseSceneEnvMap);
            widget.tooltip("Multiply scene environment radiance by Sky fill. With no environment, use the built-in sky.");
            changed |= widget.checkbox("Ground at y = 0", options.sdfGroundEnabled);
            if (options.sdfGroundEnabled)
            {
                changed |= widget.var("Ground albedo", options.sdfGroundAlbedo, 0.f, 1.f, .01f);
                changed |= widget.var("Ground half extent", options.sdfGroundHalfExtent, .001f);
            }
        }
        if (!supportsSun || !options.sdfSunEnabled) changed |= widget.checkbox("Sky and distant light", options.sdfSkyLighting);
        if (mpSdfLevel->hasSpatialFit() && options.sdfLOD != SdfLOD::MeanOnly)
            changed |= widget.checkbox("Directional kernel", options.sdfDirectionalKernel);
        if (mpSdfLevel->hasMixture())
        {
            widget.text(fmt::format("GP mixture, first component probability {:.4g}", mpSdfLevel->mixtureWeight()));
            widget.tooltip("The camera ray, shadow rays and bounces all use the same sampled component.");
        }
        if (mpSdfLevel->hasMultiscaleACF() && options.sdfDirectionalKernel && options.sdfLOD != SdfLOD::MeanOnly)
        {
            changed |= widget.checkbox(mpSdfLevel->hasKernelPair() ? "Two directional kernels" : "Multiscale ACF",
                                       options.multiscaleACF);
            widget.tooltip(mpSdfLevel->hasKernelPair()
                           ? "Each directional kernel gets half the variance. Disable to use the first kernel at full variance."
                           : "Use the fitted two-scale kernel. Disable to compare at the same variance and gradient covariance.");
        }
        const char* selected = !mCoarseSdf ? "fine" : (mOptions.sdfLOD == SdfLOD::MeanOnly ? "mean only" : "filtered");
        widget.text(fmt::format("Active LOD: {}, voxel width: {:.5g}", selected, mpSdfLevel->voxelSize()));
    }
    if (mpField && mpField->hasMaterial())
    {
        changed |= widget.dropdown("Baked SDF material", options.sdfMaterialMode);
        widget.tooltip("Auto samples all baked residuals. Coupled uses the fitted logit mean. Stochastic falls back to coupled on older bakes.");
        changed |= editBSDF(options);
        widget.tooltip("Auto uses GGX with baked roughness and metallic, Lambert otherwise. ggxFixed overrides both maps.");
        if (options.sdfBSDF == SdfBSDF::GGXFixed || (options.sdfBSDF == SdfBSDF::GGX && mpSdfMaterial && !mpSdfMaterial->hasPBR()))
        {
            changed |= widget.var("Roughness", options.sdfRoughness, 0.f, 1.f, .01f);
            changed |= widget.var("Metallic", options.sdfMetallic, 0.f, 1.f, .01f);
        }
        changed |= widget.checkbox("Show roughness (R) and metallic (G)", options.sdfPrimaryRM);
        if (options.sdfSunEnabled) changed |= widget.checkbox("Direct sunlight only", options.sdfDirectOnly);
        if (mpSdfMaterial && !mpSdfMaterial->hasNoise() && options.sdfMaterialMode == SdfMaterialMode::Stochastic)
            widget.text("Using coupled albedo. Re-bake with --material-noise to enable noise.");
    }
    changed |= widget.checkbox("Show primary albedo", options.sdfPrimaryAlbedo);
    changed |= widget.checkbox("Render cloudlike GPIS", options.cloudEnabled);
    if (options.cloudEnabled)
    {
        if (auto cloud = widget.group("Cloudlike GPIS parameters"))
        {
            if (mpDensityClipmap || options.usesUnifiedField())
            {
                changed |= cloud.var("Density world scale", options.cloudDensityWorldScale, 0.f);
                changed |= cloud.var("Density translation", options.cloudDensityTranslation);
                changed |= cloud.var("Extinction per unit density", options.cloudExtinctionScale, 0.f);
            }
            else
            {
                changed |= cloud.var("Center", options.cloudCenter);
                changed |= cloud.var("Radii", options.cloudRadii, 0.f);
                changed |= cloud.var("Mean at center", options.cloudMeanOffset);
                cloud.tooltip("Increasing the mean makes random zero crossings rarer at the same amplitude.");
            }
            changed |= cloud.var("Correlation length", options.cloudCorrelationLength, 0.f);
            changed |= cloud.var("Amplitude", options.cloudAmplitude, 0.f);
            if (mpDensityClipmap) cloud.tooltip("For a density grid the mean scales with amplitude. Positive amplitudes share the same zero crossings; zero disables cloud hits.");
            changed |= cloud.rgbColor("Albedo", options.cloudColor);
        }
    }
    if (!mpSdfLevel)
    {
        changed |= widget.dropdown("Kernel", options.kernelMode);
        if (options.usesUnifiedField())
        {
            changed |= widget.var("Clipmap update budget (ms)", options.clipmapUpdateBudgetMs, 0.f, std::numeric_limits<float>::max(), 0.1f);
            widget.tooltip("Target CPU time per frame for sampling the shared clipmap. Use 0 to finish all pending updates in one frame.");
            if (!options.usesFixedVolume())
            {
                changed |= widget.checkbox("Stationary cloud LUT", options.cloudStationaryLUT);
                widget.tooltip("Fit the local cloud mean to the survival curve of a homogeneous exponential medium.");
            }
            changed |= widget.checkbox("Interpolate density first", options.densityFirst);
            widget.tooltip("Interpolate terrain distance and density before GPIS conversion. Voxel inspection shows the original node parameters.");
            if (options.decodesDensity())
            {
                changed |= widget.checkbox("Refine density roots", options.refineDensityRoots);
                widget.tooltip("Subdivide and refit a cubic when the sampled field disagrees at the candidate hit.");
                widget.text("Octree skipping disabled for raw density.");
            }
            else
            {
                changed |= widget.var("Octree band (sigma)", options.fieldBandSigma, 0.f, std::numeric_limits<float>::max(), 0.1f);
                widget.tooltip("Skip whole same-sign regions. Smaller widths can miss more crossings. Set 0 to disable octree skipping.");
                if (options.fieldBandSigma > 0.f && !options.showsClipmapVoxels()) changed |= editNodeMargin(options);
            }
            changed |= widget.checkbox("Random lattice phase", options.randomLatticePhase);
            widget.tooltip("Shift the 1D lattice once per primary, bounce or shadow ray. The clipmap remains fixed.");
            changed |= widget.checkbox("Show clipmap voxels", options.visualizeClipmap);
            widget.tooltip("Show cells in the selected field band, colored by cloud weight. With the band disabled, this view uses two sigma.");
            changed |= widget.var("Mountain/cloud blend width", options.fieldBlendWidth, 0.f);
            widget.tooltip("World-space width of the transition between the mountain and cloud means on the shared clipmap.");
        }
        changed |= widget.var("Correlation length", options.correlationLength, 0.f);
        changed |= widget.var("Amplitude", options.amplitude, 0.f);
        if (options.kernelMode == KernelMode::Linear)
        {
            changed |= widget.var("End correlation length", options.correlationLengthEnd, 0.f);
            changed |= widget.var("End amplitude", options.amplitudeEnd, 0.f);
            changed |= widget.var("Height range (Y)", options.heightRange);
        }
        changed |= widget.var("Lattice spacing (in ell)", options.latticeSpacingInEll, 0.f, std::numeric_limits<float>::max(), 0.01f);
        widget.tooltip("Spacing between noise knots, in units of the smallest correlation length.");
        changed |= widget.var("Kernel support radius (in ell)", options.kernelRadiusInEll, 0.f, std::numeric_limits<float>::max(), 0.05f);
        widget.tooltip(
            "One-sided radius in local correlation lengths. The stationary kernel rounds its radius up to a whole number of intervals."
        );
    }
    if (!options.showsClipmapVoxels())
    {
        if (options.usesUnifiedField() || mpSdfLevel) changed |= editPairCapacity(options);
        changed |= widget.checkbox("Russian roulette", options.useRussianRoulette);
        widget.tooltip("Randomly terminate paths based on their throughput and reweight surviving paths.");
        if (options.useRussianRoulette)
        {
            changed |= widget.var("Russian roulette start bounce", options.russianRouletteStartBounce, 1u, 20u);
            widget.tooltip("Number of completed scattering events before the first survival test.");
        }
    }
    changed |= widget.var("Seed", options.seed);
    if (changed)
    {
        try
        {
            setOptions(std::move(options), {});
        }
        catch (const std::exception& e)
        {
            mError = e.what();
        }
    }
    if (!mError.empty())
        widget.textWrapped(mError);

    if (mpSdfLevel)
    {
        widget.text(fmt::format("Baked world lattice spacing: {:.5g}", mpSdfLevel->latticeSpacing()));
        return;
    }
    const bool varying = mOptions.usesUnifiedField() || mOptions.hasVaryingKernel();
    const float endLength = mOptions.usesUnifiedField() ? mOptions.cloudCorrelationLength : mOptions.correlationLengthEnd;
    const float ellMin = varying ? std::min(mOptions.correlationLength, endLength) : mOptions.correlationLength;
    const float ellMax = varying ? std::max(mOptions.correlationLength, endLength) : mOptions.correlationLength;
    const double spacing = double(mOptions.latticeSpacingInEll) * ellMin;
    widget.text(fmt::format("World lattice spacing: {:.5g}", spacing));
    if (varying && ellMin != ellMax)
        widget.text(fmt::format(
            "World support width: {:.5g} to {:.5g}", 2.0 * mOptions.kernelRadiusInEll * ellMin, 2.0 * mOptions.kernelRadiusInEll * ellMax
        ));
    else
        widget.text(fmt::format(
            "World support width: {:.5g}", varying ? 2.0 * mOptions.kernelRadiusInEll * ellMin : 2.0 * mStationaryRadius * spacing
        ));
}

void LatticeGPISPass::renderDensitySourceUI(Gui::Widgets& widget)
{
    auto group = widget.group("Cloud density source");
    if (!group) return;
    group.textbox("Density VDB", mDensityFileInput);
    group.tooltip(mOptions.usesUnifiedField() ? "The spatial kernel samples this fog grid and the mesh on the same clipmap." :
                                               "Use a fog density grid, or clear the file to use the analytic ellipsoid.");
    group.textbox("Density grid", mDensityGridInput);
    bool load = group.button("Browse density...");
    if (load)
    {
        std::filesystem::path path;
        load = openFileDialog({{"vdb", "OpenVDB density grid"}}, path);
        if (load) mDensityFileInput = path.string();
    }
    load |= group.button("Apply density", true);
    Properties props;
    if (load)
    {
        props["cloudDensityFile"] = mDensityFileInput;
        props["cloudDensityGrid"] = mDensityGridInput;
    }
    if (mpDensityClipmap)
    {
        bool useClipmap = mOptions.densityUseClipmap;
        if (group.checkbox("Use density clipmap", useClipmap)) props["densityUseClipmap"] = useClipmap;
    }
    if (mpDensityClipmap && mOptions.densityUseClipmap)
    {
        const Gui::DropdownList sizes = {{9, "9"}, {17, "17"}, {33, "33"}, {65, "65"}, {129, "129"}};
        uint32_t resolution = mOptions.densityClipmapResolution;
        uint32_t levels = mOptions.densityClipmapLevels;
        if (group.dropdown("Density nodes per axis", sizes, resolution)) props["densityClipmapResolution"] = resolution;
        if (group.var("Density levels", levels, 1u, 12u)) props["densityClipmapLevels"] = levels;
        group.text(fmt::format("Active density levels: {}   Nodes updated: {}", mpDensityClipmap->getActiveLevelCount(),
                               mpDensityClipmap->getUpdatedVoxelCount()));
    }
    if (!props.empty())
    {
        try { setProperties(props); }
        catch (const std::exception& e) { mError = e.what(); }
    }
}
