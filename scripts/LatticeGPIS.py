"""Shaderball from sparse-conv-gpis-tungsten/data/example-scenes/lattice-cubic-gpis.

Run in Mogwai at 256 x 256 for the reference framing. Each frame contributes
one sample to the linear HDR average before filmic tone mapping. The default
field is the original knob formula baked at 0.01 world units on the GPU.
For an external OpenVDB float grid, pass sdfFile and gridName to the factory.
To bake a closed mesh offline, run MeshSDFBake input.obj output.vdb --resolution 512,
then load it with render_graph_LatticeGPIS(sdfFile="output.vdb", gridName="sdf").
The bake stores exactly N samples along each axis in mesh units, negative inside.

To bake a UV albedo atlas into the same VDB, add --material. For example:
    MeshSDFBake Scene/PerforatedLayers/PerforatedLayers.obj layers.vdb --resolution 65 --material --material-resolution 16 --samples-per-cell 64
N counts SDF nodes; the independent material resolution M counts cells over the
same domain (default N-1). Only cells touched by the mesh store coefficients.
The baker clips triangles to cells and samples their area, decodes the 8-bit
sRGB texture to linear RGB, and fits each channel in logit space. Override
the shared base-color map with --albedo. For overlapping layers, optionally add
--material-layer-axis xyz to fit three local RGB position slopes. In each cell,
the baker regularizes these slopes in the principal directions of the sampled
surface positions. The ridge decreases smoothly from 1e-3 to 1e-7 as the
directional standard deviation grows from 1% to 5% of the material cell width.
Rebake existing XYZ assets to apply this change. Single-axis fits accept x, y
or z. The default is none.
In Python, falcor.bake_mesh_sdf accepts material=True, material_resolution=M,
samples_per_cell=64, albedo=path, and material_layer_axis="xyz".

Add --material-noise (Python material_noise=True) to fit a local RGB residual
covariance at each material level. This enables the XYZ fit's geometry ridge
even without position terms. Each occupied cell stores a lower triangular
factor in mat_noise_diag and mat_noise_lower. At a shaded hit the renderer
adds L*z to the fitted logit RGB, using three standard normals independent of
the geometry stream. No extra lattice or intersection evaluations are needed.
The samples have no material residual correlation between different flights.

Load layers.vdb with sdfFile as above. sdfMaterialMode="auto" samples the
residual when present. Choose "mean" for the surface-area average, "coupled"
for the fitted logit prediction, "stochastic" for that prediction plus the
residual, or "legacy" for the original shading. With no residual grids,
"stochastic" and "auto" use "coupled" on files with fitted material.
sdfPrimaryAlbedo=True outputs linear first-hit RGB and hit coverage in alpha.
Open Scene/PerforatedLayers/RenderGPIS.py for the two-layer example.
Run Scene/GroovedPlate/ValidateNoise.py for paired RGB and depth tests.

For opaque GGX reflection with a diffuse lobe, supply --roughness-map R.png
and --metallic-map M.png together with --material (Python roughness_map and
metallic_map). Both maps share the base color UVs. Grayscale and red channels
are linear, and only the base color is decoded from sRGB. --material-noise
fits the joint 5D logit residual including RGB/roughness/metallic cross terms.
sdfBSDF="auto" selects GGX for those assets and Lambert for RGB-only assets.
"ggx" uses the baked parameters if available, falling back to sdfRoughness
and sdfMetallic (defaults 0.5 and 0). "ggxFixed" always uses these constants.
"lambert" uses only the base color. These modes operate on baked SDF materials.
Both Lattice and Macrofacet accept sdfFixedAlbedo=float3(r,g,b) in linear
RGB. The default float3(-1) keeps the asset color. Macrofacet phase="ggxFixed"
uses sdfRoughness and sdfMetallic. With GGX, sdfFrostbiteDiffuse=True matches
the default StandardMaterial diffuse term. See Scene/WeatheredStatue.
For shaded mesh VDBs with sdfSunEnabled=True, connect both visibilityPair
and cosinePair to measure two directions at the same primary event. A is
sdfSunDirection and B is sdfProbeDirection (default +Y). B adds no illumination.
visibilityPair returns (hit, A, B, A*B) where A and B include front-facing
tests and visibility or Macrofacet transmission. cosinePair returns
(A*cosA, B*cosB, cosA, cosB) with clamped cosines. All channels are zero on
misses and ground hits. Macrofacet requires a sampled normal (Lambert or GGX).
The probes use separate shadow flights conditional on a common hit. They
do not model one shared 3D realization. Unconnected probes compile out.
sdfPrimaryRM=True outputs roughness and metallic in R and G. sdfDirectOnly=True
stops after direct sunlight with sdfSunEnabled=True on fitted LOD assets.
Open Scene/GroovedPlate/RenderBSDF.py or run Scene/GroovedPlate/ValidateBSDF.py.

Add --fit-lod to produce two geometry levels in one bake. The fine level uses
N SDF nodes per axis. The coarse level defaults to floor(N/2)+1 over the same
bounds. Set --coarse-resolution K to project N directly to K nodes (2 <= K < N).
Its mean is a least-squares projection of the fine grid. Local residual
covariances and the fine GP prior determine the spatial amplitude and length.
--fine-amplitude defaults to zero for a deterministic mesh. The optional
--fine-correlation-length sets the world-space prior length (default twice
the fine SDF spacing). The corresponding Python arguments are fit_lod,
fine_amplitude, fine_correlation_length and coarse_resolution.

Add --spatial-fit (Python spatial_fit=True) to --fit-lod for anisotropy.
The bake estimates a symmetric precision matrix at each coarse node from the
3D residual gradient covariance. At every ray direction d, the shader first
projects each corner to ell = 1 / sqrt(d^T Q d), then interpolates the eight
lengths. The mean, sigma and projected length are trilinear. The 1D lattice
and cubic Hermite intersection use the same per-flight sampling as before.
Set sdfDirectionalKernel=False to compare the scalar length on the same asset.
Scene/PerforatedLayers/ValidateSpatial.py compares rotated and oblique views.

For surface moment matching use --fit-lod --moment-fit surface (Python
fit_lod=True, moment_fit="surface"). Triangles are clipped to coarse cells.
Surface samples contribute area-weighted moments to the eight adjacent
nodes. The baker adds the fine prior variance to Var(-mu) and its derivative
variance to Cov(n - grad(mu)). It fits the absolute scale of Q by matching
sigma^2 Q to this gradient covariance, bounding the principal lengths.
Use moment_fit="gradient" to keep the original ACF amplitude, or "none"
(default) for the original scalar or spatial_fit path. The moment modes
enable directional rendering automatically and work without a texture.
The ray uses interpolated d^T Q d and a cubic Hermite segment. At a hit,
the tangent gradient is conditioned on the actual slope of this cubic.
Scene/GroovedPlate/Validate.py compares the three fits with a triangle reference.

The optional Bay Cedar kernel pair stores two independent precision tensors
on the filtered level. Each component has half the total variance. They use
the same knots and a single cubic per interval. Set multiscaleACF=False to
use the first tensor with full variance. See Scene/isBayCedar/README.md.

For a Bay Cedar mixture VDB, each camera path selects one GP using the
baked global probability. Its shadow and bounce rays retain that choice.
Use the filtered level and directional kernels. RunMixture.py in the same
scene folder reproduces the shared, separate-mean and full experiments.

For an SDF with fitted LODs, sdfSkyLighting=True selects the mountain sky
and distant key. The default retains the original area light. To compare
the textured Ridge mesh at 512 and 64 nodes per axis in this lighting, run
python Scene/MountainCloud/ValidateMountainSpatial.py in the Falcor environment.
It writes a two-level VDB, linear images and metrics to build/mountain-512-64.
Add --sun to render the same comparison under directional light, with output
in the sun subfolder. In a single-surface SDF LOD with baked material, set
sdfSunEnabled=True to replace the broad key with explicit shadow rays at
diffuse hits. sdfSunDirection points from the hit towards the sun in world
space, sdfSunIrradiance gives RGB irradiance on a perpendicular surface, and
sdfSunSkyScale sets the ambient sky strength. The sun is off by default.

For shaded unified fields, useNEE=True samples continuous direct lighting.
useMIS=True combines that proposal with BSDF sampling using squared solid-angle
PDFs. With useMIS=False only the light proposal estimates direct emission
where it has support. With useNEE=False only BSDF escapes contribute to
continuous illumination. Directional sunlight remains explicit in all modes.
importanceSampleEnv=True uses the scene HDR luminance pyramid when available.

For ordinary tabulated .gpis objects, set shaderballReference=True and
useMirrorNEE=True to guide the two transverse mirror-gradient components
toward the built-in square light. This requires useNEE=True. With useMIS=True,
the competing PDF is induced by the conditional gradient distribution. Set
shaderballSize to the side length (default 5, fixed power) and shaderballEnvScale
to 0 for a black environment (default 1). The ground is controlled separately.
Weave and joint-grid materials retain their original reflection sampler.
All three default to True in LatticeGPISPass. Camera and mirror escapes have
unit weight. Primary diagnostics and sdfDirectOnly bypass environment sampling.

With --material, the baker samples the mesh and fits material coefficients
against each level's own mean and gradient. Material density scales with the
geometry by default. To control it independently, set --coarse-material-resolution
(Python coarse_material_resolution). To reproduce the subpixel-hole comparison,
run python Scene/PerforatedLayers/ValidateSubpixel.py --api D3D12 (or Vulkan)
in the Falcor Python environment. It bakes the fields, renders both at 12 x 12
and writes comparison.svg and metrics.json to build/perforated-subpixel.
Select sdfLOD="fine", "meanOnly" (coarse geometry with zero noise), or
"filtered" (coarse geometry with the fitted spatial kernel). The default
"auto" selects one geometry and material level for the SDF asset from its
nearest view depth and the output pixel size. It switches to filtered when a
pixel footprint spans a coarse cell. sdfMaterialMode independently controls
the albedo within that level. In the primary albedo view, sdfPrimaryDistance=True
writes the first-hit distance in alpha, with -1 on a miss.

For a closed static triangle mesh, open GPIS > Browse and choose an OBJ, PLY
or glTF file. Alternatively set meshFile when creating the graph:
    graph = render_graph_LatticeGPIS(meshFile=r"D:/models/relief.obj",
                                     clipmapResolution=33, clipmapLevels=8)
The coarsest level covers the model. Finer levels follow the camera and halve
the voxel width at each step. The panel reports the finest active voxel width
in model units. Increase the level count to resolve smaller details up close
without increasing the cost of each grid. Supported grids have 9, 17, 33, 65
or 129 nodes per axis, and 1 to 12 levels. Set amplitude to 0 to inspect the
mesh geometry alone; the noise lattice spacing is independent of SDF resolution.

For meshes with UVs, GPIS can use an external base-color texture shared by
the triangles (for OBJ, the material's map_Kd). Override it with the
baseColorTexture property or GPIS > Browse texture. At each hit the pass
projects onto the nearest source triangle and interpolates its corner UVs.
Open Scene/UVSphere/RenderGPIS.py in Mogwai for a textured example.

Open Scene/CloudAndSurface/RenderGPIS.py for a cloud-like GPIS intersecting
the textured sphere. Each ray scatters at the first zero crossing of either
field. Move or resize the cloud with cloudCenter and cloudRadii in world
units. Its stationary kernel uses cloudCorrelationLength and cloudAmplitude.
Increasing cloudMeanOffset above zero makes crossings rarer at fixed amplitude.
Toggle surfaceEnabled and cloudEnabled to inspect either field individually.

Open Scene/SmokeDensity/RenderGPIS.py to use the density grid from Falcor's
media/test_scenes/volumes/smoke.vdb. Set cloudDensityFile and cloudDensityGrid
to load another nonnegative, zero-background OpenVDB float grid. The cloud
has its own camera-following densityClipmapResolution and densityClipmapLevels.
cloudDensityWorldScale and cloudDensityTranslation place the VDB in the scene.
cloudExtinctionScale converts density to target extinction per world unit;
cloudCorrelationLength sets the GPIS microstructure scale in world units.
The conversion approximates volume extinction. Set cloudDensityFile to an
empty string to use the analytic cloud again.

Scene/SmokeComparison/Compare.py compares illuminated smoke on the native
grids with clipmaps disabled. VolumeReferencePass reads the original density.
BakedGPISPass reads a separate gpisMean VDB containing the normalized mean
and stored kernel parameters, then samples the random field's zero crossings.
The script caches the conversion under build/gpis-bakes. Both paths use the
same directional light, isotropic phase, scattering albedo and background.
Their linear transmittance and single-scattering radiance can be captured as EXR.

Scene/MountainCloud/RenderGPIS.py uses kernelMode="spatial" with meshFile
and cloudDensityFile. One world-space clipmap stores the mean, amplitude,
correlation length and cloud shading weight at each node. clipmapResolution
and clipmapLevels control this shared layout. fieldBlendWidth is measured in
world-distance units. The field transitions between the mesh and density
parameters before the ray samples its first zero crossing.

Scene/MountainCloud/RenderSunrise.py uses the same spatial mode with a
textured mountain range and an instanced Disney cloud bank. See Sunrise.md
in that directory for asset preparation. On a textured spatial clipmap,
sdfSunEnabled traces shadows through both materials. Set sunriseSky=True
for a stylized sunrise background, sky fill and camera aerial perspective.
Set randomLatticePhase=True to translate the 1D lattice independently for
each primary, secondary and shadow flight in the spatial clipmap. This leaves
the world-space clipmap and camera jitter unchanged. The default is False.
Set densityFirst=True to interpolate raw density and terrain distance before
decoding the GPIS parameters. This experiment disables octree band skipping.
With refineDensityRoots=True, verify the candidate against the sampled field
and refit shorter cubic segments when needed. Both options default to False.
See Scene/MountainCloud/ValidateSunriseOrder.py for the matched PT controls.
Run Scene/MountainCloud/ValidateSunrisePhase.py to compare the two phases
with a separate triangle and heterogeneous-volume path tracer.

For a standalone cloud with a fixed LOD, run this command from the repo root
with the built tools on PATH.
    CloudGPISBake Scene/MountainCloud/CloudBand.vdb build/cloud-lod/CloudBand-512-64.vdb --resolution 512 --coarse-resolution 64
Open Scene/MountainCloud/RenderCloudLOD.py in Mogwai or pass cloudLODFile
to the graph factory. cloudLOD selects "fine", "point", "average", "isotropic"
or "directional". The latter two match the local value and gradient covariance
of the unresolved mean plus the fine prior. They share a scalar extinction
calibration and differ by the projection of the precision tensor onto the ray.
The "calibrated" and "averageCalibrated" variants independently match local
survival on 24 lines per active node with two prefix lengths. They share the
same random paths. The first keeps the directional kernel, the second uses
the average-density mean and the constant fine prior. Rendering keeps the
full cubic intersection. Set --transmission-samples to an even number
(default 64) or 0 to skip both variants.
Use --grid, --amplitude, --correlation-length and --extinction-scale to change
the input or prior at bake time. The validation script in the same directory,
ValidateCloudLOD.py, reads both the VDB and its JSON sidecar.

Open Scene/MountainCloud/RenderMountainLOD.py to compare fixed levels of
the mountain alone. It bakes one OpenVDB asset and accepts "fine",
"meanOnly", and "filtered" through set_mountain_lod() in the Mogwai console.
Scene/MountainCloud/ValidateMountainLOD.py compares these levels against the
fine reference with paired ray samples.

For tabulated .gpis fields, open RenderGPIS.py from Scene/ChessSet,
Scene/CoffeeMug, Scene/DragonGPIS or Scene/Statue. In Mogwai use
set_lattice_mode(0) for the default single lattice, set_lattice_mode(1)
for Tungsten's two-level blend or set_lattice_mode(2) to target the local
gradient variance. The same choices are available through --lattice-mode.
The scene scripts supply latticeBaseEll from the original stationary length
for each object. A zero component uses that object's minimum length. Both
two-level modes use independent lattices at lengths L = base * 2.5^j,
with default spacing 0.5 L and support radius 3 L per level. See
Scene/TungstenGPIS/README.md for object order and validation commands.

Live kernels default to latticeSpacingInEll=0.5 and kernelRadiusInEll=3.0.
For fixed two-scale .cloudpair grids, cloudPairSpacing=2 (default) uses
latticeSpacingInEll times each length and caches the long unit process at
its own knots. Set 1 to evaluate both convolutions at short endpoints, or
0 to restore the common short spacing. See Scene/MountainCloud/SpatialSpacing.md.
Other native LOD assets default to a common spacing of 0.5 times the minimum
correlation length across levels and axes. For cloudLODFile only, adjust
latticeSpacingInEll to change this ratio at render time. The asset's mean,
kernel and previously fitted transmission correction are held fixed.
Re-bake old clouds to update the calibration to the default spacing.
See Scene/MountainCloud/ValidateCloudSpacing.py for the controlled sweep.
The support radius is measured in units of the local length.
The stationary support boundary rounds up to the next lattice knot.

The reference nonstationary preset can be selected in the Mogwai console:
    m.getGraph("LatticeGPIS").get_pass("GPIS").set_properties({
        "kernelMode": "linear", "heightRange": float2(0.0, 0.6),
        "correlationLength": 0.1, "correlationLengthEnd": 0.032,
        "amplitude": 0.05, "amplitudeEnd": 0.0016,
    })
"""

from falcor import *


def render_graph_LatticeGPIS(graph=None, renderer="LatticeGPISPass", denoise="off", denoise_options=None, **field_and_kernel):
    """Use 'guided' for first-hit statistics or 'plain' for the color-only filter.
    Tabulated .gpis scenes also support stat-depth, stat-normal and stat-specular.

    GPISDenoisePass accumulates samples internally. Denoise.raw exposes the
    unfiltered mean of the same samples. Denoise.output feeds the tone mapper.
    """
    stat_modes = ("stat-depth", "stat-normal", "stat-specular")
    if denoise not in ("off", "plain", "guided", *stat_modes):
        raise ValueError(f"Unknown GPIS denoising mode {denoise!r}.")
    if denoise in stat_modes and not str(field_and_kernel.get("sdfFile", "")).lower().endswith(".gpis"):
        raise ValueError("Statistical guidance requires a tabulated .gpis scene.")
    if denoise != "off" and renderer != "LatticeGPISPass":
        raise ValueError("GPIS denoising requires first-hit outputs from LatticeGPISPass.")
    if graph is None:
        graph = RenderGraph("LatticeGPIS")
    field_and_kernel.setdefault("seed", 20261024)
    graph.create_pass("GPIS", renderer, field_and_kernel)
    if denoise == "off":
        graph.create_pass("Accumulate", "AccumulatePass", {"precisionMode": "Single"})
        graph.add_edge("GPIS.color", "Accumulate.input")
        hdr_output = "Accumulate.output"
    else:
        options = dict(denoise_options or {})
        options["mode"] = denoise
        graph.create_pass("Denoise", "GPISDenoisePass", options)
        channels = ("color", "normalDepth", "albedoRoughness", "hitInfo")
        if denoise in stat_modes:
            channels += ("statDepth0", "statDepth1", "statNormal", "statDiag", "statCross")
        for channel in channels:
            graph.add_edge("GPIS." + channel, "Denoise." + channel)
        hdr_output = "Denoise.output"
    graph.create_pass("Filmic", "ToneMapper", {
        "operator": "HejiHableAlu",
        "autoExposure": False,
        "useSceneMetadata": False,
        "outputFormat": "RGBA8UnormSrgb",
    })
    graph.add_edge(hdr_output, "Filmic.src")
    graph.mark_output("Filmic.dst")
    return graph


if "m" in globals():
    import os
    m.addGraph(render_graph_LatticeGPIS(denoise=os.getenv("FALCOR_GPIS_DENOISE", "off")))
