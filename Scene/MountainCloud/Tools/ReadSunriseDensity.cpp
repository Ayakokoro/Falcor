// Read the Sunrise density grid as a dense ZYX stream for PrepareTwoScaleCloud.py.
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <iostream>
#include <vector>

int main(int argc, char** argv)
{
    if (argc != 5) return 1;
    const int nx = std::stoi(argv[2]), ny = std::stoi(argv[3]), nz = std::stoi(argv[4]);
    if (nx <= 0 || ny <= 0 || nz <= 0) return 1;
    openvdb::initialize();
    openvdb::io::File input(argv[1]);
    input.open();
    auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(input.readGrid("density"));
    if (!grid || grid->background() != 0.f) return 2;

    const openvdb::Vec3d origin(-6., 0., -5.5);
    if (!grid->transform().isLinear() || (grid->indexToWorld(openvdb::Vec3d(0.)) - origin).length() > 1.e-6)
        return 3;
    for (int i = 0; i < 3; ++i)
    {
        openvdb::Vec3d axis(0.);
        axis[i] = 1.;
        if ((grid->indexToWorld(axis) - origin - axis * .021).length() > 1.e-6)
        {
            std::cerr << "Expected the axis-aligned Sunrise layout with spacing 0.021.\n";
            return 3;
        }
    }

    auto acc = grid->getConstAccessor();
    std::vector<float> row(nx);
    if (_setmode(_fileno(stdout), _O_BINARY) == -1) return 4;
    for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
        {
            for (int x = 0; x < nx; ++x)
                row[x] = acc.getValue(openvdb::Coord(x, y, z));
            if (std::fwrite(row.data(), sizeof(float), row.size(), stdout) != row.size()) return 4;
        }
    return 0;
}
