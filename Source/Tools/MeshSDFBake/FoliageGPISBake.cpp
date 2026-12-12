// Offline GPIS for the material-separated triangle chunks produced by PrepareBayCedar.py.
#include "DensityGridUtils.h"
#include "VDBAssetWriter.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace
{
using V = openvdb::Vec3s;
using I = openvdb::Coord;
using Json = nlohmann::json;
namespace fs = std::filesystem;

// All geometry computations below are in voxel units. Keep a narrow band of
// bark distances and oriented crossings, and two area integrals per node.
struct Node
{
    float distance2 = 1.f;
    float bark = 0.f, leaf = 0.f;
    int16_t crossing[3] = {};
    uint8_t votes = 0;
};

float edgeDistance2(const V& p, const V& e)
{
    const float t = std::clamp(p.dot(e) / e.lengthSqr(), 0.f, 1.f);
    return (p - t * e).lengthSqr();
}

struct Baker
{
    int n;
    V origin;
    float h;
    I offset, dims;
    std::vector<Node> data;
    double area[2] = {};
    uint64_t counts[2] = {};

    Baker(int resolution, const Json& model) : n(resolution)
    {
        const auto& bounds = model.at("bounds");
        const auto low = bounds.at(0).get<std::array<float,3>>();
        const auto high = bounds.at(1).get<std::array<float,3>>();
        const V lo(low.data()), hi(high.data());
        const V ext = hi - lo;
        h = std::max({ext.x(), ext.y(), ext.z()}) / float(n - 7);
        if (!(std::isfinite(h) && h > 0.f)) throw std::runtime_error("Invalid bounds");
        origin = (lo + hi) * .5f - V(.5f * (n - 1) * h);
        // The on-disk grids share the cubic SDF domain. Do not allocate the
        // large empty top/bottom of the cube in the temporary arrays.
        for (int k = 0; k < 3; ++k)
        {
            if (!(ext[k] > 0 && std::isfinite(ext[k]))) throw std::runtime_error("Invalid extent");
            offset[k] = std::max(0, int(std::floor((lo[k] - origin[k]) / h)) - 3);
            dims[k] = n - 2 * offset[k];
        }
        data.resize(size_t(dims.x()) * dims.y() * dims.z());
        std::cout << "Grid " << n << "^3, h = " << h << ", working region " << dims << std::endl;
    }

    Node& at(int x, int y, int z) { return data[x + dims.x() * (y + dims.y() * z)]; }
    Node& at(I p) { return at(p.x(),p.y(),p.z()); }

    // Subdivide long faces for area quadrature. Each centroid distributes
    // its full patch area over eight nodes with a trilinear tent filter.
    void deposit(const V& a, const V& b, const V& c, float weight, bool leaf)
    {
        const float ab = (a-b).lengthSqr(), bc = (b-c).lengthSqr(), ca = (c-a).lengthSqr();
        if (std::max({ab,bc,ca}) > .64f)
        {
            const V& x = ab >= bc && ab >= ca ? a : bc >= ca ? b : c;
            const V& y = ab >= bc && ab >= ca ? b : bc >= ca ? c : a;
            const V& z = ab >= bc && ab >= ca ? c : bc >= ca ? a : b;
            const V mid = (x + y) * .5f;
            deposit(x, mid, z, .5f * weight, leaf);
            deposit(mid, y, z, .5f * weight, leaf);
            return;
        }
        const V p = (a + b + c) * (1.f / 3.f);
        const int i = int(p.x()), j = int(p.y()), k = int(p.z());
        const V f = p - V(float(i),float(j),float(k));
        for (int z = 0; z < 2; ++z)
        for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x)
        {
            Node& node = at(i+x, j+y, k+z);
            (leaf ? node.leaf : node.bark) += weight * (x ? f.x() : 1-f.x()) *
                (y ? f.y() : 1-f.y()) * (z ? f.z() : 1-f.z());
        }
    }

    void triangle(V a, V b, V c, bool leaf)
    {
        const V ab = b-a, bc = c-b, ca = a-c, normal = ab.cross(c-a);
        const float norm2 = normal.lengthSqr();
        if (!(norm2 > 0.f)) return;
        const float mass = .5f * std::sqrt(norm2);
        area[leaf] += mass;
        deposit(a,b,c,mass,leaf);
        if (leaf) return; // An open leaf does not enclose a solid.

        I lo, hi;
        for (int k = 0; k < 3; ++k)
        {
            lo[k] = int(std::ceil(std::min({a[k],b[k],c[k]})));
            hi[k] = int(std::floor(std::max({a[k],b[k],c[k]})));
        }
        // Oriented winding from each of the three axial projections.
        for (int k = 0; k < 3; ++k)
        {
            if (normal[k] == 0.f) continue;
            const int u = (k+1)%3, v = (k+2)%3;
            I p;
            for (p[v] = lo[v]; p[v] <= hi[v]; ++p[v])
            for (p[u] = lo[u]; p[u] <= hi[u]; ++p[u])
            {
                auto inside = [&](const V& r, const V& s) {
                    const V& start = normal[k] > 0.f ? r : s;
                    const V& end = normal[k] > 0.f ? s : r;
                    const double dx = double(end[u])-start[u], dy = double(end[v])-start[v];
                    const double e = dx * (double(p[v])-start[v]) - dy * (double(p[u])-start[u]);
                    return e > 0. || (e == 0. && (dy > 0. || (dy == 0. && dx < 0.)));
                };
                if (!inside(a,b) || !inside(b,c) || !inside(c,a)) continue;
                const float t = a[k] - ((p[u]-a[u])*normal[u] + (p[v]-a[v])*normal[v])/normal[k];
                p[k] = int(std::ceil(std::clamp(t, float(lo[k]-1), float(hi[k]+1))));
                at(p).crossing[k] += normal[k] < 0.f ? 1 : -1;
            }
        }
        // Exact closest point distance truncated at one cell.
        const V na = normal.cross(ab), nb = normal.cross(bc), nc = normal.cross(ca);
        for (int z = lo.z()-1; z <= hi.z()+1; ++z)
        for (int y = lo.y()-1; y <= hi.y()+1; ++y)
        for (int x = lo.x()-1; x <= hi.x()+1; ++x)
        {
            const V p{float(x),float(y),float(z)};
            const float projection = (p-a).dot(normal);
            float& best = at(x,y,z).distance2;
            if (projection*projection >= best * norm2) continue;
            const float d2 = (p-a).dot(na) >= 0 && (p-b).dot(nb) >= 0 && (p-c).dot(nc) >= 0 ?
                projection*projection / norm2 :
                std::min({edgeDistance2(p-a,ab), edgeDistance2(p-b,bc), edgeDistance2(p-c,ca)});
            best = std::min(best, d2);
        }
    }

    void loadChunk(const fs::path& path, bool leaf)
    {
        // This reader is deliberately restricted to the binary layout written
        // by PrepareBayCedar.py. It keeps only one mesh chunk in memory.
        std::ifstream file(path, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        auto line = [&]() { std::string s; std::getline(file,s); return s; };
        auto expect = [&](const std::string& s) {
            if (line() != s) throw std::runtime_error("Unsupported chunk layout: " + path.string());
        };
        auto count = [&](const std::string& part) {
            std::string s = line(), prefix = "element " + part + " ";
            if (s.compare(0,prefix.size(),prefix)) throw std::runtime_error("Missing " + part);
            size_t size = std::stoull(s.substr(prefix.size()));
            if (!size || size > 1000000) throw std::runtime_error("Invalid chunk size");
            return size;
        };
        expect("ply");
        expect("format binary_little_endian 1.0");
        std::vector<V> vertices(count("vertex"));
        for (const char* name : {"x","y","z","nx","ny","nz"}) expect(std::string("property float ") + name);
        const size_t faces = count("face");
        expect("property list uchar uint vertex_indices");
        expect("end_header");
        for (V& v : vertices)
        {
            float p[6];
            file.read(reinterpret_cast<char*>(p), sizeof(p));
            for (int k=0;k<3;++k)
            {
                v[k] = (p[k] - origin[k]) / h - offset[k];
                if (!(v[k] >= 1.f && v[k] < dims[k]-2.f)) throw std::runtime_error("Vertex outside model bounds");
            }
        }
        std::vector<uint8_t> indices(faces*13);
        file.read(reinterpret_cast<char*>(indices.data()), indices.size());
        for (size_t i=0; i<faces; ++i)
        {
            const uint8_t* face = indices.data()+13*i;
            if (face[0]!=3) throw std::runtime_error("Non-triangle face");
            uint32_t idx[3];
            std::memcpy(idx,face+1,sizeof(idx));
            triangle(vertices.at(idx[0]), vertices.at(idx[1]), vertices.at(idx[2]), leaf);
        }
        counts[leaf] += faces;
    }

    void signBark()
    {
        for (int k=0;k<3;++k)
        {
            const int u = (k+1)%3, v = (k+2)%3;
            I p;
            for (p[v]=0; p[v]<dims[v]; ++p[v])
            for (p[u]=0; p[u]<dims[u]; ++p[u])
            {
                int winding=0;
                for (p[k]=0; p[k]<dims[k]; ++p[k]) winding += at(p).crossing[k];
                // Reject open scanlines instead of filling the space behind them.
                if (winding != 0) continue;
                for (p[k]=0; p[k]<dims[k]; ++p[k])
                {
                    Node& nd=at(p);
                    winding += nd.crossing[k];
                    if (winding>0) ++nd.votes;
                }
            }
        }
    }

    void write(const fs::path& output);
};

// Isotropic projected area is A/2 for two-sided sheets and A/4 for
// closed branches (entering crossings only). Both areas here are in h^2.
void Baker::write(const fs::path& output)
{
    using F = openvdb::FloatGrid;
    using Color = openvdb::Vec3SGrid;
    const float ell = .32f*h, woodEll = .55f*h, spacing = .5f*ell;
    auto transform = openvdb::math::Transform::createLinearTransform(h);
    transform->postTranslate(openvdb::Vec3d(origin));
    auto volume = [&](const char* name, float outside) {
        auto grid = F::create(outside);
        grid->setName(name);
        grid->setTransform(transform);
        grid->fill(openvdb::CoordBBox(I(0),I(n-1)), outside, true);
        return grid;
    };
    auto mean = volume("mean_L1", h), sigma = volume("sigma_L1", 0.f), length = volume("ell_L1", ell);
    auto mu = mean->getAccessor(), sd = sigma->getAccessor(), ls = length->getAccessor();

    const V wood(.21f,.106f,.048f), green(.116f,.275f,.035f);
    auto logit = [](V color) {
        for (int i=0;i<3;++i) color[i] = std::log(color[i]/(1.f-color[i]));
        return color;
    };
    auto cellTransform = transform->copy();
    cellTransform->postTranslate(openvdb::Vec3d(.5*h));
    auto colors = Color::create(green), logits = Color::create(logit(green)), zeros = Color::create(V(0.f));
    for (auto g : {colors,logits,zeros}) g->setTransform(cellTransform);
    auto rgb = colors->getAccessor(), base = logits->getAccessor(), zero = zeros->getAccessor();
    colors->insertMeta("material_version",openvdb::Int32Metadata(1));
    colors->insertMeta("material_resolution",openvdb::Int32Metadata(n-1));
    colors->insertMeta("material_layer_axis",openvdb::Int32Metadata(-1));

    uint64_t solid = 0, porous = 0, materials = 0;
    double totals[2] = {};
    for (int z = 1; z < dims.z()-1; ++z)
    for (int y = 1; y < dims.y()-1; ++y)
    for (int x = 1; x < dims.x()-1; ++x)
    {
        const Node& nd = at(x,y,z);
        totals[0] += nd.bark;
        totals[1] += nd.leaf;
        const I p = I(x,y,z) + offset;
        const bool inside = nd.votes >= 2;
        const bool resolved = inside || (nd.distance2 < 1.f &&
            (at(x-1,y,z).votes >= 2 || at(x+1,y,z).votes >= 2 ||
             at(x,y-1,z).votes >= 2 || at(x,y+1,z).votes >= 2 ||
             at(x,y,z-1).votes >= 2 || at(x,y,z+1).votes >= 2));
        float m = h, s = 0.f, l = ell;
        if (resolved)
        {
            m = (inside ? -h : h) * std::sqrt(nd.distance2);
            s = .035f*h;
            l = woodEll;
            if (inside) ++solid;
        }
        const float rate = .5f*nd.leaf + (resolved ? 0.f : .25f*nd.bark);
        if (!inside && rate > 0.f)
        {
            const float u = GPISDensity::normalizedMean(GPISDensity::kSqrtTwoPi * (ell/h) * rate);
            if (u < 4.f && .24f*h*u < m)
            {
                m = .24f*h*u;
                s = .24f*h;
                l = ell;
                ++porous;
            }
        }
        if (s > 0.f)
        {
            mu.setValue(p,m);
            sd.setValue(p,s);
            if (l != ell) ls.setValue(p,l);
        }
        // Filter the two surface areas over this material cell. The empty
        // domain carries no records and never enters the color average.
        float b=0.f, f=0.f;
        for (int i=0;i<8;++i)
        {
            const Node& corner = at(x+(i&1),y+((i>>1)&1),z+(i>>2));
            b += corner.bark;
            f += corner.leaf;
        }
        if (b+f > 0.f)
        {
            const V color = (b*wood + f*green) / (b+f);
            rgb.setValue(p,color);
            base.setValue(p,logit(color));
            zero.setValue(p,V(0.f));
            ++materials;
        }
    }
    for (int k=0;k<2;++k)
    {
        if (!(area[k] > 0.) || std::abs(totals[k]/area[k]-1.) > 1.e-4)
            throw std::runtime_error("Lost surface area while voxelizing");
        std::cout << (k ? "Leaf" : "Bark") << " area " << area[k]*h*h << " retained " << totals[k]/area[k] << std::endl;
    }
    std::cout << "Solid interior nodes " << solid << ", stochastic canopy nodes " << porous
              << ", material cells " << materials << std::endl;
    if (!solid || !porous) throw std::runtime_error("No resolved wood or foliage. Increase the grid resolution.");
    std::vector<Node>().swap(data);

    // One resolution. The native mesh GPIS reader uses the base grid for
    // metadata and a deterministic control, and the filtered slot for the
    // spatial kernel. Share the same mean and material trees between them.
    auto header = mean->copyGrid();
    header->setName("sdf");
    header->insertMeta("gpis.lodVersion",openvdb::Int32Metadata(1));
    header->insertMeta("gpis.fineSigma",openvdb::FloatMetadata(0.f));
    header->insertMeta("gpis.fineEll",openvdb::FloatMetadata(ell));
    header->insertMeta("gpis.minEll",openvdb::FloatMetadata(ell));
    header->insertMeta("gpis.maxEll",openvdb::FloatMetadata(woodEll));
    header->insertMeta("gpis.latticeSpacing",openvdb::FloatMetadata(spacing));
    header->insertMeta("gpis.kernelRadiusInEll",openvdb::FloatMetadata(3.f));
    openvdb::GridPtrVec grids{header,mean,sigma,length};
    for (const std::string suffix : {"","_L1"})
    {
        for (const std::string name : {"mat_albedo","mat_u0","mat_c","mat_bx","mat_by","mat_bz"})
        {
            auto grid = (name=="mat_albedo" ? colors : name=="mat_u0" ? logits : zeros)->copyGrid();
            grid->setName(name+suffix);
            grids.push_back(grid);
        }
    }
    GPIS::writeVDBAsset(output,grids);
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc != 4) throw std::invalid_argument("Usage: FoliageGPISBake <Bay Cedar geometry directory> <output.vdb> <nodes per axis>");
        const fs::path root(argv[1]), output(argv[2]);
        size_t parsed = 0;
        const int n = std::stoi(argv[3], &parsed);
        if (argv[3][parsed] != '\0' || n < 65 || n > 769 || output.extension() != ".vdb")
            throw std::invalid_argument("Expected 65 to 769 grid nodes per axis and a .vdb output");
        std::ifstream input(root/"model.json");
        if (!input) throw std::runtime_error("Missing model.json. Run PrepareBayCedar.py first.");
        const Json model = Json::parse(input);
        openvdb::initialize();
        Baker baker(n,model);
        for (int part = 0; part < 2; ++part)
        {
            const char* name = part ? "leaves" : "bark";
            const auto& meta = model.at("parts").at(name);
            const int chunks = meta.at("chunks").get<int>();
            for (int i=0;i<chunks;++i)
            {
                std::ostringstream filename;
                filename << name << "-" << std::setw(3) << std::setfill('0') << i << ".ply";
                baker.loadChunk(root/filename.str(),part!=0);
            }
            if (baker.counts[part] != meta.at("triangles").get<uint64_t>())
                throw std::runtime_error("Triangle count does not match model.json");
            std::cout << name << ": " << baker.counts[part] << " triangles" << std::endl;
        }
        baker.signBark();
        baker.write(output);
        std::cout << output << std::endl;
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
