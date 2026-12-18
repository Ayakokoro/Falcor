#include "../../../LargeSceneVoxelization/VisibleMaterialFile.h"
#include <iostream>

// Load each independent asset with Falcor's existing production file readers.
// This also checks the companion fingerprints explicitly after packaging.
int main(int argc, char** argv)
{
    namespace vm = VisibleMaterialFile;
    static_assert(sizeof(VisibilityMask::Data) == 68);
    if (argc < 2) return 2;
    for (int i = 1; i < argc; ++i)
    {
        const std::string path = argv[i];
        const auto grid = vm::fingerprint(path);
        std::ifstream geometry(path, std::ios::binary);
        uint32_t depth = 0;
        geometry.seekg(56); // v4 header, after GridData
        if (!geometry.read(reinterpret_cast<char*>(&depth), 4)) return 3;
        vm::Reader material(path + ".vmat", depth, grid);
        material.validateMasks(path + ".vbm");
        const auto count = material.header.nodeCount;
        const auto packed = material.readPacked(0, count);
        const auto masks = VisibilityMaskFile::read(path + ".vbm", count, grid);
        for (uint32_t k = 0; k < count; ++k)
            if (packed.records[k].sourceMask != masks[k].sourceLobes()) return 4;
        std::cout << path << "  VBM1 " << count << " records, " << packed.lobes.size() << " lobes\n";
    }
}
