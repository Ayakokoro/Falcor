// Validation only. Give two separately fitted fields the same conservative
// length bounds without resampling any of the grids or changing the input files.
#include <openvdb/openvdb.h>
#include <algorithm>
#include <filesystem>
#include <stdexcept>

int main(int argc, char** argv)
{
    if (argc != 4 || std::filesystem::exists(argv[3])) return 1;
    openvdb::initialize();
    openvdb::io::File source(argv[1]), other(argv[2]);
    source.open();
    other.open();
    auto grids = source.getGrids();
    auto ref = other.readGridMetadata("sdf");
    for (auto& grid : *grids)
    {
        if (grid->getName() != "sdf") continue;
        if (grid->transform() != ref->transform()) return 2;
        const float shortest = std::min(grid->metaValue<float>("gpis.minEll"), ref->metaValue<float>("gpis.minEll"));
        const float longest = std::max(grid->metaValue<float>("gpis.maxEll"), ref->metaValue<float>("gpis.maxEll"));
        grid->insertMeta("gpis.minEll", openvdb::FloatMetadata(shortest));
        grid->insertMeta("gpis.maxEll", openvdb::FloatMetadata(longest));
        grid->insertMeta("gpis.latticeSpacing", openvdb::FloatMetadata(.5f * shortest));
        openvdb::io::File output(argv[3]);
        output.write(*grids);
        output.close();
        return 0;
    }
    return 3;
}
