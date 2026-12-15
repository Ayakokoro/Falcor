// Exchange the single-resolution FoliageGPISBake field with a NumPy fitter.
// Volumes use little-endian float32 [z, y, x]. The origin is the first node.
#include <openvdb/openvdb.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Grid = openvdb::FloatGrid;
using Coord = openvdb::Coord;

namespace
{
void exportGrid(const Grid& grid, const Coord& dim, const fs::path& path)
{
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    auto src = grid.getConstAccessor();
    std::vector<float> row(dim.x());
    for (int z = 0; z < dim.z(); ++z)
        for (int y = 0; y < dim.y(); ++y)
        {
            for (int x = 0; x < dim.x(); ++x)
                row[x] = src.getValue(Coord(x, y, z));
            out.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
        }
    out.close();
}

void updateGrid(Grid& grid, const Coord& dim, const fs::path& path, bool nonnegative)
{
    if (fs::file_size(path) != size_t(dim.x()) * dim.y() * dim.z() * sizeof(float))
        throw std::runtime_error("Unexpected array size in " + path.string());
    std::ifstream in;
    in.exceptions(std::ios::badbit | std::ios::failbit);
    in.open(path, std::ios::binary);
    auto dst = grid.getAccessor();
    std::vector<float> row(dim.x());
    for (int z = 0; z < dim.z(); ++z)
        for (int y = 0; y < dim.y(); ++y)
        {
            in.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            for (int x = 0; x < dim.x(); ++x)
            {
                float v = row[x];
                if (!std::isfinite(v) || (nonnegative && v < 0))
                    throw std::runtime_error("Invalid sample in " + path.string());
                // Preserve uniform tiles in the large empty part of the tree.
                const Coord xyz(x, y, z);
                if (v != dst.getValue(xyz)) dst.setValue(xyz, v);
            }
        }
}

// Missing second-component scalar fields reuse the corresponding first grid.
// An independent field must cover the same dense domain with its own tree.
void addOptionalScalar(openvdb::GridPtrVec& grids, const Grid& first, const Coord& dim,
                       const fs::path& path, const char* name, bool nonnegative)
{
    if (!fs::exists(path)) return;
    auto grid = first.deepCopy();
    grid->setName(name);
    updateGrid(*grid, dim, path, nonnegative);
    grids.push_back(grid);
}

// Sylvester's criterion on the stored float32 entries, evaluated in double
// precision as in MountainGPISVolume. The off-diagonal order is xy, xz, yz.
bool positiveDefinite(const openvdb::Vec3d& d, const openvdb::Vec3d& o)
{
    const double det = d.x() * d.y() * d.z() + 2. * o.x() * o.y() * o.z() -
                       d.x() * o.z() * o.z() - d.y() * o.y() * o.y() - d.z() * o.x() * o.x();
    return d.x() > 0. && d.x() * d.y() > o.x() * o.x() && std::isfinite(det) && det > 0.;
}

// The fitter stores Q in voxel coordinates as float32 [z,y,x,6]. The shader
// evaluates r^T Q r for a displacement in world units, so Q_world = Q / h^2.
void addPrecision(openvdb::GridPtrVec& grids, const Grid& mean, const Coord& dim, const fs::path& path,
                  double h, double minEll, double maxEll, bool second)
{
    if (fs::file_size(path) != size_t(dim.x()) * dim.y() * dim.z() * 6 * sizeof(float))
        throw std::runtime_error("Unexpected array size in " + path.string());
    if (!(h > 0. && std::isfinite(h) && maxEll >= minEll && std::isfinite(maxEll)))
        throw std::runtime_error("Invalid voxel size or GPIS length bounds");
    const double scale = 1. / (h * h);
    const double maxQ = 1. / (minEll * minEll), minQ = 1. / (maxEll * maxEll);
    auto diag = openvdb::Vec3SGrid::create(openvdb::Vec3s(float(maxQ)));
    auto off = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.f));
    diag->setName(second ? "precision_diag2_L1" : "precision_diag_L1");
    off->setName(second ? "precision_off2_L1" : "precision_off_L1");
    diag->setTransform(mean.transform().copy());
    off->setTransform(mean.transform().copy());

    std::ifstream in;
    in.exceptions(std::ios::badbit | std::ios::failbit);
    in.open(path, std::ios::binary);
    std::vector<float> row(6 * dim.x());
    auto dstDiag = diag->getAccessor(), dstOff = off->getAccessor();
    for (int z = 0; z < dim.z(); ++z)
        for (int y = 0; y < dim.y(); ++y)
        {
            in.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            for (int x = 0; x < dim.x(); ++x)
            {
                const auto* q = row.data() + 6 * x;
                const openvdb::Vec3s d(float(q[0] * scale), float(q[1] * scale), float(q[2] * scale));
                const openvdb::Vec3s o(float(q[3] * scale), float(q[4] * scale), float(q[5] * scale));
                const openvdb::Vec3d D(d), O(o);
                if (!positiveDefinite(D, O))
                    throw std::runtime_error("Non-positive-definite precision in " + path.string());
                // Check the declared principal length bounds using shifted
                // matrices, allowing for rounding in the stored float values.
                if (!positiveDefinite(D - openvdb::Vec3d(minQ * .99998), O) ||
                    !positiveDefinite(openvdb::Vec3d(maxQ * 1.00002) - D, -O))
                    throw std::runtime_error("Precision outside GPIS length bounds in " + path.string());
                const Coord p(x, y, z);
                dstDiag.setValue(p, d);
                dstOff.setValue(p, o);
            }
        }
    // Collapse uniform air into active tiles, retaining the dense node domain.
    diag->tree().prune();
    off->tree().prune();
    grids.push_back(diag);
    grids.push_back(off);
}
}

int main(int argc, char** argv) try
{
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool exporting = mode == "export" && argc == 4;
    const bool pair = mode == "apply-pair";
    const bool mixture = mode == "apply-mixture";
    const bool directional = mode == "apply-directional" || pair || mixture;
    const bool validApply = mixture ? (argc == 7 || argc == 8)
                                    : ((mode == "apply" || directional) && argc >= 5 && argc <= (directional ? 7 : 6));
    if (!exporting && !validApply)
        throw std::runtime_error("Usage: CedarField export source.vdb folder | apply source.vdb folder dest.vdb [ratio] | "
                                 "apply-directional|apply-pair source.vdb folder dest.vdb [ratio [maxEllInH]] | "
                                 "apply-mixture source.vdb folder dest.vdb ratio maxEllInH [probabilityOfFirst]");
    double weight = .5;
    if (argc == 8)
    {
        size_t end;
        weight = std::stod(argv[7], &end);
        if (argv[7][end] != '\0' || !(weight >= 0. && weight <= 1.))
            throw std::runtime_error("Expected probabilityOfFirst in [0,1]");
    }
    const fs::path source(argv[2]), folder(argv[3]);
    openvdb::initialize();
    openvdb::io::File file(source.string());
    file.open();
    auto grids = file.getGrids();
    auto grid = [&](const std::string& name) {
        for (auto& g : *grids)
            if (g->getName() == name)
                if (auto p = openvdb::gridPtrCast<Grid>(g)) return p;
        throw std::runtime_error("Missing float grid " + name);
    };
    auto mean = grid("mean_L1"), sigma = grid("sigma_L1"), ell = grid("ell_L1"), sdf = grid("sdf");
    const auto box = mean->evalActiveVoxelBoundingBox();
    if (box.min() != Coord(0) || !box.volume() || !mean->transform().isLinear() ||
        sdf->metaValue<float>("gpis.fineSigma") != 0.f || (*mean)["gpis.spatialVersion"])
        throw std::runtime_error("Expected a FoliageGPISBake field");
    for (auto& g : {mean, sigma, ell, sdf})
        if (g->evalActiveVoxelBoundingBox() != box || g->activeVoxelCount() != box.volume() ||
            g->transform() != mean->transform())
            throw std::runtime_error("Expected identical dense domains for foliage grids");

    const auto dim = box.dim();
    const auto origin = mean->transform().indexToWorld(box.min());
    const double h = mean->voxelSize().x();
    const float minEll = sdf->metaValue<float>("gpis.minEll");
    float ratio = (*sdf)["gpis.latticeSpacingInEll"] ? sdf->metaValue<float>("gpis.latticeSpacingInEll") : .5f;
    if (argc >= 6)
    {
        size_t end;
        ratio = std::stof(argv[5], &end);
        if (argv[5][end] != '\0') throw std::runtime_error("Invalid spacing ratio");
    }
    const float step = minEll * ratio;
    if (!(minEll > 0 && step > 0 && std::isfinite(step))) throw std::runtime_error("Invalid lattice spacing");
    if (argc >= 7)
    {
        // Keep the original wood and scalar length grids intact. A wider
        // directional kernel needs the same upper bound at upload and trace time.
        size_t end;
        const float maxEll = float(h * std::stod(argv[6], &end));
        if (argv[6][end] != '\0' || !std::isfinite(maxEll) || maxEll < sdf->metaValue<float>("gpis.maxEll"))
            throw std::runtime_error("maxEllInH must be finite and cover the source field");
        sdf->insertMeta("gpis.maxEll", openvdb::FloatMetadata(maxEll));
    }
    if (exporting)
    {
        fs::create_directories(folder);
        exportGrid(*mean, dim, folder / "mean.f32");
        exportGrid(*sigma, dim, folder / "sigma.f32");
        exportGrid(*ell, dim, folder / "ell.f32");
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(folder / "field.json");
        out << std::setprecision(17)
            << "{\n  \"shape\": [" << dim.z() << ", " << dim.y() << ", " << dim.x() << "],"
            << "\n  \"origin\": [" << origin.x() << ", " << origin.y() << ", " << origin.z() << "],"
            << "\n  \"voxel_size\": " << h << ",\n  \"min_ell\": " << minEll << ",\n  \"spacing\": " << step << "\n}\n";
        out.close();
    }
    else
    {
        const fs::path dest(argv[4]);
        if (dest.extension() != ".vdb" || (fs::exists(dest) && fs::equivalent(source, dest)))
            throw std::runtime_error("Provide a .vdb destination distinct from the input");
        updateGrid(*mean, dim, folder / "mean.f32", false);
        sdf->setTree(mean->treePtr());
        if (mixture || fs::exists(folder / "sigma.f32")) updateGrid(*sigma, dim, folder / "sigma.f32", true);
        if (mixture)
        {
            addOptionalScalar(*grids, *mean, dim, folder / "mean2.f32", "mean2_L1", false);
            addOptionalScalar(*grids, *sigma, dim, folder / "sigma2.f32", "sigma2_L1", true);
            mean->insertMeta("gpis.mixtureVersion", openvdb::Int32Metadata(1));
            mean->insertMeta("gpis.mixtureWeight", openvdb::FloatMetadata(float(weight)));
        }
        if (directional)
        {
            const float maxEll = sdf->metaValue<float>("gpis.maxEll");
            addPrecision(*grids, *mean, dim, folder / "precision.f32", h, minEll, maxEll, false);
            mean->insertMeta("gpis.spatialVersion", openvdb::Int32Metadata(1));
            mean->insertMeta("gpis.momentFit", openvdb::StringMetadata("gradient"));
            if (pair || mixture)
                addPrecision(*grids, *mean, dim, folder / "precision2.f32", h, minEll, maxEll, true);
            if (pair)
            {
                // Version 1 sums two independent kernels. Each gets half of
                // sigma_L1 squared, so the stored total amplitude is unchanged.
                mean->insertMeta("gpis.kernelPairVersion", openvdb::Int32Metadata(1));
            }
        }
        if (argc >= 6)
        {
            sdf->insertMeta("gpis.latticeSpacingInEll", openvdb::FloatMetadata(ratio));
            sdf->insertMeta("gpis.latticeSpacing", openvdb::FloatMetadata(step));
        }
        if (!dest.parent_path().empty()) fs::create_directories(dest.parent_path());
        openvdb::io::File output(dest.string());
        output.write(*grids, *file.getMetadata());
        output.close();
    }
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
