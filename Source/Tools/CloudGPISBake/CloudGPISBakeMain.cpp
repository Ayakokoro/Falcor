#include "CloudGPISLOD.h"
#include "VDBAssetWriter.h"
#include <args.hxx>
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>
#include <iostream>

int main(int argc, char** argv)
{
    CloudGPISLOD::Options o;
    args::ArgumentParser parser("Bake a VDB fog density into a fine GP cloud and four coarse LOD variants.");
    args::HelpFlag help(parser, "help", "Show usage.", {'h', "help"});
    args::Positional<std::string> source(parser, "input.vdb", "Source density file.", args::Options::Required);
    args::Positional<std::string> output(parser, "output.vdb", "Two-level output VDB and JSON report.", args::Options::Required);
    args::ValueFlag<std::string> name(parser, "name", "Source float grid (default density).", {"grid"}, "density");
    args::ValueFlag<int> fine(parser, "N", "Fine nodes per axis.", {"resolution"}, o.fineResolution);
    args::ValueFlag<int> coarse(parser, "K", "Coarse nodes per axis.", {"coarse-resolution"}, o.coarseResolution);
    args::ValueFlag<float> sigma(parser, "sigma", "Fine amplitude in world units.", {"amplitude"}, o.sigma);
    args::ValueFlag<float> ell(parser, "ell", "Fine correlation length in world units.", {"correlation-length"}, o.ell);
    args::ValueFlag<float> extinction(parser, "scale", "Extinction per unit density.", {"extinction-scale"}, o.extinctionScale);
    args::ValueFlag<int> samples(parser, "count", "Even paths per calibration line, zero disables.", {"transmission-samples"}, o.transmissionSamples);
    try
    {
        parser.ParseCLI(argc, argv);
        namespace fs = std::filesystem;
        const fs::path input(args::get(source)), path(args::get(output));
        const auto reportPath = fs::path(path).replace_extension(".json");
        if (path == reportPath || (fs::exists(path) && fs::equivalent(input, path)) ||
            (fs::exists(reportPath) && fs::equivalent(input, reportPath)))
            throw std::invalid_argument("Specify separate input, output VDB and JSON paths.");
        o.fineResolution = args::get(fine);
        o.coarseResolution = args::get(coarse);
        o.sigma = args::get(sigma);
        o.ell = args::get(ell);
        o.extinctionScale = args::get(extinction);
        o.transmissionSamples = args::get(samples);
        const auto start = std::chrono::steady_clock::now();
        auto density = GPISDensity::readFloatGrid(input, args::get(name));
        auto r = CloudGPISLOD::fit(*density, o);
        openvdb::GridPtrVec grids{r.fine, r.point, r.average, r.mean, r.sigma, r.ell, r.precisionDiag, r.precisionOff};
        if (r.calibrated) grids.push_back(r.calibrated);
        if (r.averageCalibrated) grids.push_back(r.averageCalibrated);
        GPIS::writeVDBAsset(path, grids);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        const auto lo = r.fine->indexToWorld(openvdb::Coord(0)), hi = r.fine->indexToWorld(openvdb::Coord(o.fineResolution - 1));
        auto vec = [](const auto& v) { return nlohmann::json::array({v[0], v[1], v[2]}); };
        nlohmann::json report = {
            {"source", input.string()}, {"grid", args::get(name)}, {"fine_resolution", o.fineResolution},
            {"coarse_resolution", o.coarseResolution}, {"sigma", o.sigma}, {"ell", o.ell}, {"extinction_scale", o.extinctionScale},
            {"min_ell", r.fine->metaValue<float>("cloud.minEll")}, {"lattice_spacing", r.fine->metaValue<float>("cloud.latticeSpacing")},
            {"transmission_samples", o.transmissionSamples}, {"average_calibrated", bool(r.averageCalibrated)},
            {"bounds_min", vec(lo)}, {"bounds_max", vec(hi)}, {"density_min", vec(r.densityBounds.minPoint)},
            {"density_max", vec(r.densityBounds.maxPoint)}, {"vdb_bytes", fs::file_size(path)}, {"bake_seconds", elapsed.count()}
        };
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(reportPath);
        out << report.dump(2) << '\n';
        out.close();
        std::cout << path << " (" << o.fineResolution << "^3 -> " << o.coarseResolution << "^3, " << elapsed.count() << " s)\n";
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
