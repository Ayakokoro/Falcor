#include "MeshSDFBake.h"
#include <args.hxx>
#include <chrono>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    args::ArgumentParser parser("Bake a closed triangle mesh to a full-domain OpenVDB float grid named sdf (negative inside).");
    args::HelpFlag help(parser, "help", "Show usage.", {'h', "help"});
    args::Positional<std::string> mesh(parser, "mesh", "Input triangle mesh.", args::Options::Required);
    args::Positional<std::string> output(parser, "output", "Output OpenVDB file or joint sample file (.jsm).", args::Options::Required);
    args::Flag joint(parser, "", "Export fine SDF and clipped albedo observations for scripts/JointGPIS.py.", {"joint-samples"});
    args::ValueFlag<int> resolution(parser, "N", "Number of grid samples per axis, e.g. 256 or 512.", {'r', "resolution"}, 0, args::Options::Required);
    args::ValueFlag<double> padding(parser, "fraction", "Padding on each side as a fraction of the longest mesh dimension (default 0.02).",
                                    {"padding-fraction"}, MeshSDF::kDefaultPaddingFraction);
    args::Flag material(parser, "", "Also bake surface-area average albedo and geometry-conditioned RGB material.", {"material"});
    args::Flag materialNoise(parser, "", "Fit the joint material residual covariance in logit space.", {"material-noise"});
    args::ValueFlag<std::string> roughness(parser, "texture", "Linear roughness map (R). Requires --metallic-map.", {"roughness-map"});
    args::ValueFlag<std::string> metallic(parser, "texture", "Linear metallic map (R). Requires --roughness-map.", {"metallic-map"});
    args::ValueFlag<int> materialResolution(parser, "M", "Material cells per axis (default N-1).", {"material-resolution"});
    args::ValueFlag<int> samples(parser, "count", "Target uniform surface samples per occupied cell (default 32).", {"samples-per-cell"});
    args::ValueFlag<std::string> albedo(parser, "texture", "Override the shared UV base-color map.", {"albedo"});
    args::ValueFlag<std::string> layerAxis(parser, "axis", "Local albedo position terms: none, x, y, z or xyz.", {"material-layer-axis"});
    args::Flag fitLod(parser, "", "Also fit a coarse GP mean, amplitude and length and refit its surface material.", {"fit-lod"});
    args::Flag spatialFit(parser, "", "Fit a directional ray kernel from the 3D coarse SDF residual.", {"spatial-fit"});
    args::Flag multiscaleACF(parser, "", "Fit two gradient-matched scales to the residual ACF. Requires --moment-fit gradient or surface.", {"multiscale-acf"});
    args::ValueFlag<int> acfRange(parser, "N", "Include distant voxel and surface pairs up to N coarse cells (2..64). Requires --multiscale-acf.", {"acf-range-cells"});
    args::ValueFlag<float> acfSplitLimit(parser, "beta", "Maximum fitted split (0..0.99, default 0.99). Use 0.84 for the original range.", {"acf-split-limit"});
    args::ValueFlag<std::string> momentFit(parser, "mode", "Fit surface gradient covariance. Use gradient for ACF amplitude or surface for surface variance.", {"moment-fit"});
    args::ValueFlag<int> coarseResolution(parser, "K", "Project the fine SDF directly onto K nodes per axis (default floor(N/2)+1).", {"coarse-resolution"});
    args::ValueFlag<int> coarseMaterialResolution(parser, "M1", "Material cells per coarse axis (default scales with geometry).", {"coarse-material-resolution"});
    args::ValueFlag<float> fineAmplitude(parser, "sigma", "Fine GP prior amplitude, in mesh units (default 0).", {"fine-amplitude"});
    args::ValueFlag<float> fineLength(parser, "ell", "Fine GP correlation length, in mesh units (default two fine grid spacings).", {"fine-correlation-length"});
    try
    {
        parser.ParseCLI(argc, argv);
        const int n = args::get(resolution);
        const auto start = std::chrono::steady_clock::now();
        MeshSDF::BakeOptions options;
        options.jointSamples = bool(joint);
        if (material || joint)
        {
            auto& mat = options.material.emplace();
            mat.noise = bool(materialNoise);
            if (roughness) mat.roughnessMap = args::get(roughness);
            if (metallic) mat.metallicMap = args::get(metallic);
            if (materialResolution) mat.resolution = args::get(materialResolution);
            if (samples) mat.samplesPerCell = args::get(samples);
            if (albedo) mat.albedo = args::get(albedo);
            if (layerAxis) mat.layerAxis = args::get(layerAxis);
        }
        else if (materialResolution || samples || albedo || layerAxis || materialNoise || roughness || metallic)
            throw std::invalid_argument("Enable --material to use material bake options.");
        if (fitLod)
        {
            auto& lod = options.lod.emplace();
            lod.spatialFit = bool(spatialFit);
            lod.multiscaleACF = bool(multiscaleACF);
            if (acfRange) lod.acfRangeCells = args::get(acfRange);
            if (acfSplitLimit)
            {
                if (!multiscaleACF) throw std::invalid_argument("Enable --multiscale-acf to set --acf-split-limit.");
                lod.acfSplitLimit = args::get(acfSplitLimit);
            }
            if (momentFit) lod.momentFit = args::get(momentFit);
            if (coarseResolution) lod.coarseResolution = args::get(coarseResolution);
            if (coarseMaterialResolution) lod.coarseMaterialResolution = args::get(coarseMaterialResolution);
            if (fineAmplitude) lod.fineAmplitude = args::get(fineAmplitude);
            if (fineLength) lod.fineCorrelationLength = args::get(fineLength);
        }
        else if (fineAmplitude || fineLength || coarseResolution || coarseMaterialResolution || spatialFit || momentFit ||
                 multiscaleACF || acfRange || acfSplitLimit)
            throw std::invalid_argument("Enable --fit-lod to set the coarse grid or the fine GP prior.");
        const float spacing = MeshSDF::bake(args::get(mesh), args::get(output), n, args::get(padding), options);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << args::get(output) << " (" << n << " x " << n << " x " << n << ", voxel spacing " << spacing
                  << ", " << elapsed.count() << " s)\n";
        return 0;
    }
    catch (const args::Help&)
    {
        std::cout << parser;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
