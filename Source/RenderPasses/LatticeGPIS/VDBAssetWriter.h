#pragma once
#include <filesystem>
#include <random>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4146 4244 4267 4275 4456 4996)
#endif
#include <openvdb/openvdb.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace GPIS
{
// Publish only a complete VDB. A private staging directory also isolates concurrent writers.
inline void writeVDBAsset(const std::filesystem::path& output, const openvdb::GridPtrVec& grids)
{
    if (!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path());
    std::random_device random;
    std::filesystem::path staging;
    do
    {
        staging = output;
        staging += "." + std::to_string(random()) + ".tmp";
    } while (!std::filesystem::create_directory(staging));
    const auto path = staging / "asset.vdb";
    try
    {
        openvdb::io::File file(path.string());
        file.write(grids);
        file.close();
        std::filesystem::rename(path, output);
    }
    catch (...)
    {
        std::error_code ignore;
        std::filesystem::remove(path, ignore);
        std::filesystem::remove(staging, ignore);
        throw;
    }
    std::error_code ignore;
    std::filesystem::remove(staging, ignore);
}
}
