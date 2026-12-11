#include "MeshSDFBake.h"
#include <args.hxx>
#include <chrono>
#include <iostream>

int main(int argc, char** argv)
{
    args::ArgumentParser parser("Bake a closed triangle mesh to a full-domain OpenVDB float grid named sdf (negative inside).");
    args::HelpFlag help(parser, "help", "Show usage.", {'h', "help"});
    args::Positional<std::string> mesh(parser, "mesh", "Input triangle mesh.", args::Options::Required);
    args::Positional<std::string> output(parser, "output.vdb", "Output OpenVDB file.", args::Options::Required);
    args::ValueFlag<int> resolution(parser, "N", "Number of grid samples per axis, e.g. 256 or 512.", {'r', "resolution"}, 0, args::Options::Required);
    args::ValueFlag<double> padding(parser, "fraction", "Padding on each side as a fraction of the longest mesh dimension (default 0.02).",
                                    {"padding-fraction"}, MeshSDF::kDefaultPaddingFraction);
    try
    {
        parser.ParseCLI(argc, argv);
        const int n = args::get(resolution);
        const auto start = std::chrono::steady_clock::now();
        const float spacing = MeshSDF::bake(args::get(mesh), args::get(output), n, args::get(padding));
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
