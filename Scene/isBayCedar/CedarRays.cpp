// Offline two-sided mesh supervision for the Bay Cedar visibility fit.
// Build from the repo root with cl /std:c++17 /EHsc /O2 /openmp /Iexternal/include Scene/isBayCedar/CedarRays.cpp
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace
{
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Vec = std::array<float, 3>;
using Index = std::array<int, 3>;
constexpr float radius = 4.f;

Vec sub(const Vec& a, const Vec& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec cross(const Vec& a, const Vec& b)
{
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
float dot(const Vec& a, const Vec& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

struct Hit { float t, u, w; uint32_t triangle; };
// Optional sidecar per chord. The normal faces -d and t is signed in grid
// units, measured from the center. A miss writes four zeros.
struct FirstHit { Vec normal; float t; };
static_assert(sizeof(FirstHit)==4*sizeof(float));

struct Triangle
{
    Vec a, e1, e2;

    // Moller-Trumbore without face culling. The interval is [0,4] in either direction.
    bool intersects(const Vec& p, const Vec& d, Hit& hit) const
    {
        const Vec v = cross(d,e2);
        const float det = dot(v,e1);
        if (det == 0.f) return false;
        const Vec r = sub(p,a);
        const float inv = 1.f/det;
        const float u = dot(r,v)*inv;
        if (!(u >= 0.f && u <= 1.f)) return false;
        const Vec q = cross(r,e1);
        const float w = dot(d,q)*inv;
        if (!(w >= 0.f && w+u <= 1.f)) return false;
        const float t = dot(e2,q)*inv;
        if (!(t >= 0.f && t <= radius)) return false;
        hit.t=t;
        hit.u=u;
        hit.w=w;
        return true;
    }
};

struct Grid
{
    Index n;
    Vec origin;
    float h;
    std::vector<Triangle> mesh;
    bool keepNormals;
    std::vector<Vec> normals;
    std::vector<std::array<uint32_t,3>> normalIndices;
    std::vector<uint32_t> offsets, refs;

    Grid(const Json& info, bool withNormals) : keepNormals(withNormals)
    {
        n = info.at("shape").get<Index>();
        std::reverse(n.begin(),n.end());
        h = info.at("voxel_size").get<float>();
        origin = info.at("origin").get<Vec>();
        for (int d : n)
            if (d < 3 || d > 1024) throw std::runtime_error("Invalid shape");
        if (!(h > 0.f && std::isfinite(h))) throw std::runtime_error("Invalid voxel width");
        offsets.resize(n[0]*n[1]*n[2]+1);
    }

    uint32_t index(const Index& p) const { return p[0]+n[0]*(p[1]+n[1]*p[2]); }

    // Until the second pass the triangle stores three vertex positions. Bounding
    // boxes conservatively include every intersected cell and may include extras.
    template<typename Func>
    void cells(const Triangle& tri, Func f) const
    {
        Index lo, hi;
        for (int k=0;k<3;++k)
        {
            lo[k] = int(std::min({tri.a[k],tri.e1[k],tri.e2[k]}));
            hi[k] = int(std::max({tri.a[k],tri.e1[k],tri.e2[k]}));
        }
        for (int z=lo[2]; z<=hi[2]; ++z)
        for (int y=lo[1]; y<=hi[1]; ++y)
        for (int x=lo[0]; x<=hi[0]; ++x) f(index({x,y,z}));
    }

    void loadChunk(const fs::path& path)
    {
        std::ifstream input(path,std::ios::binary);
        input.exceptions(std::ios::failbit | std::ios::badbit);
        auto line = [&]() { std::string s; std::getline(input,s); return s; };
        auto expect = [&](const std::string& s) {
            if (line() != s) throw std::runtime_error("Unsupported PLY: " + path.string());
        };
        auto count = [&](const std::string& part) {
            const std::string s = line(), prefix = "element "+part+" ";
            if (s.compare(0,prefix.size(),prefix)) throw std::runtime_error("Missing "+part);
            size_t m = std::stoull(s.substr(prefix.size()));
            if (!m || m>1000000) throw std::runtime_error("Invalid chunk size");
            return m;
        };
        expect("ply");
        expect("format binary_little_endian 1.0");
        std::vector<Vec> v(count("vertex"));
        for (const char* name : {"x","y","z","nx","ny","nz"}) expect(std::string("property float ")+name);
        const size_t faces=count("face");
        expect("property list uchar uint vertex_indices");
        expect("end_header");
        std::vector<float> vertices(v.size()*6);
        input.read(reinterpret_cast<char*>(vertices.data()),vertices.size()*sizeof(float));
        const uint32_t first=uint32_t(normals.size());
        if (keepNormals)
            for (size_t i=0;i<v.size();++i)
                normals.push_back({vertices[i*6+3],vertices[i*6+4],vertices[i*6+5]});
        for (size_t i=0;i<v.size();++i)
        for (int k=0;k<3;++k)
        {
            float x=(vertices[i*6+k]-origin[k])/h;
            if (!(x>0.f && x<n[k]-1)) throw std::runtime_error("Geometry outside the grid");
            v[i][k]=x;
        }
        std::vector<uint8_t> indices(faces*13);
        input.read(reinterpret_cast<char*>(indices.data()),indices.size());
        for (size_t i=0;i<faces;++i)
        {
            const uint8_t* f=indices.data()+i*13;
            if (f[0]!=3) throw std::runtime_error("Expected triangle");
            uint32_t a[3];
            std::memcpy(a,f+1,sizeof(a));
            mesh.push_back({v.at(a[0]),v.at(a[1]),v.at(a[2])});
            if (keepNormals) normalIndices.push_back({first+a[0],first+a[1],first+a[2]});
            cells(mesh.back(),[&](uint32_t id){++offsets[id];});
        }
    }

    void build(const fs::path& path)
    {
        std::ifstream file(path/"model.json");
        const auto model=Json::parse(file);
        mesh.reserve(model.at("triangles").get<size_t>());
        if (keepNormals) normalIndices.reserve(model.at("triangles").get<size_t>());
        for (auto label : {"leaves","bark"})
        {
            const auto& part=model.at("parts").at(label);
            const size_t start=mesh.size();
            for (int i=0; i<part.at("chunks").get<int>(); ++i)
            {
                std::ostringstream name;
                name << label << '-' << std::setfill('0') << std::setw(3) << i << ".ply";
                loadChunk(path/name.str());
            }
            if (mesh.size()-start != part.at("triangles").get<size_t>())
                throw std::runtime_error("Triangle count mismatch");
        }
        uint64_t total=0;
        for (auto& x : offsets)
        {
            total+=x;
            if (total>UINT32_MAX) throw std::runtime_error("Too many cell references");
            x=uint32_t(total);
        }
        refs.resize(total);
        for (uint32_t i=0;i<mesh.size();++i)
        {
            auto& tri=mesh[i];
            cells(tri,[&](uint32_t id){refs[--offsets[id]]=i;});
            tri.e1=sub(tri.e1,tri.a);
            tri.e2=sub(tri.e2,tri.a);
        }
        std::cout << mesh.size() << " triangles, " << refs.size() << " cell references" << std::endl;
    }

    FirstHit shading(const Hit& hit, const Vec& d) const
    {
        const auto& ids=normalIndices[hit.triangle];
        Vec n;
        for (int k=0;k<3;++k)
            n[k]=(1.f-hit.u-hit.w)*normals[ids[0]][k]+hit.u*normals[ids[1]][k]+hit.w*normals[ids[2]][k];
        if (!(dot(n,n)>1e-16f))
        {
            const auto& tri=mesh[hit.triangle];
            n=cross(tri.e1,tri.e2);
        }
        const float scale=(dot(d,n)>0.f ? -1.f : 1.f)/std::sqrt(dot(n,n));
        for (auto& x : n) x*=scale;
        return {n,hit.t};
    }

    // Keep the exact half-ray tests of the visibility dataset. For a full
    // chord traversed in +d, the first hit on the negative half is the
    // farthest hit from the center along -d. Store its signed parameter.
    bool hit(const Vec& p, const Vec& d, Hit* first=nullptr, bool negative=false) const
    {
        bool found=false;
        Index cell, step;
        Vec next, delta;
        for (int k=0;k<3;++k)
        {
            cell[k]=int(std::floor(p[k]));
            step[k]=d[k]<0.f ? -1 : 1;
            delta[k]=d[k]!=0.f ? std::abs(1.f/d[k]) : std::numeric_limits<float>::infinity();
            next[k]=d[k]!=0.f ? (float(cell[k]+int(step[k]>0))-p[k])/d[k] : delta[k];
        }
        // Outside the volume is air. The PLY bounds and the margin around the
        // canopy ensure every sampled center starts in the valid grid.
        for (;;)
        {
            const uint32_t id=index(cell);
            for (uint32_t j=offsets[id];j<offsets[id+1];++j)
            {
                Hit h;
                if (!mesh[refs[j]].intersects(p,d,h)) continue;
                if (!first) return true;
                if (negative) h.t=-h.t;
                if (!found || h.t<first->t)
                {
                    h.triangle=refs[j];
                    *first=h;
                    found=true;
                }
            }
            const int axis = next[0]<next[1] ? (next[0]<next[2]?0:2) : (next[1]<next[2]?1:2);
            if (next[axis]>radius || (found && !negative && next[axis]>first->t)) return found;
            cell[axis]+=step[axis];
            if (cell[axis]<0 || cell[axis]>=n[axis]-1) return found;
            next[axis]+=delta[axis];
        }
    }
};

struct Random
{
    uint64_t state;
    float next()
    {
        uint64_t v=(state+=0x9e3779b97f4a7c15ull);
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
        v=(v^(v>>27))*0x94d049bb133111ebull;
        return (float((v^(v>>31))>>41)+.5f)*(1.f/8388608.f);
    }
};

struct Record { Vec center, direction; float front, back; };
static_assert(sizeof(Record)==8*sizeof(float));

void sample(const Grid& grid, const fs::path& base, const fs::path& output, int count, uint32_t seed,
            const fs::path& normalPath)
{
    std::vector<Index> nodes;
    {
        const auto path=base/"sigma.f32";
        std::ifstream sigma(path,std::ios::binary);
        sigma.exceptions(std::ios::badbit|std::ios::failbit);
        const auto n=grid.n;
        if (fs::file_size(path)!=(grid.offsets.size()-1)*sizeof(float))
            throw std::runtime_error("Invalid sigma size");
        std::vector<float> plane(n[0]*n[1]);
        for (int z=0;z<n[2];++z)
        {
            sigma.read(reinterpret_cast<char*>(plane.data()),plane.size()*sizeof(float));
            for (int y=0;y<n[1];++y)
            for (int x=0;x<n[0];++x)
            {
                if (!(plane[x+n[0]*y]>.1f*grid.h)) continue;
                if (x==0 || y==0 || z==0 || x>=n[0]-1 || y>=n[1]-1 || z>=n[2]-1)
                    throw std::runtime_error("Unexpected canopy at grid boundary");
                nodes.push_back({x,y,z});
            }
        }
    }
    if (nodes.empty()) throw std::runtime_error("No canopy nodes");
    std::cout << nodes.size() << " nodes, " << count*nodes.size() << " chords" << std::endl;
    std::ofstream out(output,std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    uint64_t hits[4]={};
    const int batch=65536;
    std::vector<Record> data(batch*count);
    std::ofstream sidecar;
    std::vector<FirstHit> firstHits;
    if (grid.keepNormals)
    {
        sidecar.exceptions(std::ios::badbit|std::ios::failbit);
        sidecar.open(normalPath,std::ios::binary);
        firstHits.resize(batch*count);
    }
    for (int start=0;start<int(nodes.size());start+=batch)
    {
        const int end=std::min(int(nodes.size()),start+batch);
        #pragma omp parallel for schedule(dynamic,128)
        for (int i=start;i<end;++i)
        {
            const auto& node=nodes[i];
            Random rng{(uint64_t(seed)<<32)|grid.index(node)};
            for (int j=0;j<count;++j)
            {
                Vec p;
                for (int k=0;k<3;++k) p[k]=float(node[k])+(rng.next()-.5f);
                const float z=rng.next()*2.f-1.f, phi=rng.next()*6.28318530718f;
                const float r=std::sqrt(1.f-z*z);
                const Vec d{r*std::cos(phi),r*std::sin(phi),z};
                Hit first;
                const bool front=grid.hit(p,{-d[0],-d[1],-d[2]},grid.keepNormals ? &first : nullptr,true);
                const bool back=grid.hit(p,d,grid.keepNormals && !front ? &first : nullptr);
                const int idx=(i-start)*count+j;
                data[idx]={p,d,float(front),float(back)};
                if (grid.keepNormals) firstHits[idx]=front || back ? grid.shading(first,d) : FirstHit{};
            }
        }
        const size_t samples=(end-start)*count;
        out.write(reinterpret_cast<char*>(data.data()),samples*sizeof(Record));
        if (grid.keepNormals) sidecar.write(reinterpret_cast<char*>(firstHits.data()),samples*sizeof(FirstHit));
        for (size_t i=0;i<samples;++i) ++hits[int(data[i].front)+2*int(data[i].back)];
    }
    out.close();
    if (grid.keepNormals) sidecar.close();
    std::cout << "No hit / front only / back only / both: ";
    for (auto value : hits) std::cout << value << ' ';
    std::cout << std::endl;
}
} // namespace

int main(int argc, char** argv) try
{
    if (argc!=6 && argc!=7)
        throw std::runtime_error("Usage: CedarRays geometry base output.f32 chordsPerNode seed [firstNormals.f32]");
    const auto begin=std::chrono::steady_clock::now();
    const fs::path base=argv[2];
    std::ifstream field(base/"field.json");
    Grid grid(Json::parse(field),argc==7);
    const int count=std::stoi(argv[4]);
    const auto seed=std::stoull(argv[5]);
    if (count<=0 || count>256 || seed>UINT32_MAX) throw std::runtime_error("Invalid count or seed");
    grid.build(argv[1]);
    sample(grid,base,argv[3],count,uint32_t(seed),argc==7 ? argv[6] : "");
    std::cout << "Total seconds " << std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count() << std::endl;
    return 0;
}
catch (const std::exception& ex)
{
    std::cerr << ex.what() << std::endl;
    return 1;
}
