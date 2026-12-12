// Offline converter for the four reference GPIS scenes. All output nodes are in world space.
// See SourceField.h for the original VDB transforms and interpolation rules.
#include "SourceField.h"
#include "../../Source/RenderPasses/LatticeGPIS/TabulatedGPISFormat.h"
#include <Imath/half.h>
#include <blosc.h>
#include <tbb/parallel_for.h>
#include <tbb/global_control.h>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace TabulatedFormat;
struct Domain
{
    std::string name;
    std::array<double,3> lo;
    double h;
    std::array<uint32_t,3> count;
    int sigmaAxis, ellAxis; // -1 for a fully spatial parameter
    std::array<float,3> tint;
    float roughness, metallic;
    uint32_t material = 0;
};

std::vector<Domain> domains(const std::string& scene)
{
    if (scene=="ChessSet")
        return {{"black",{-.693,.524,.360},.003,{462,115,114},0,1,{.222793f,.204053f,.189238f},.085f,1},
                {"white",{-.690,.524,-.699},.003,{462,115,113},0,0,{.742643f,.680177f,.630795f},.085f,1}};
    if (scene=="CoffeeMug")
        return {{"coffee",{-.95,.05,-.95},1.9/212,{213,213,213},-1,-1,{.6f,1,1},.07f,1,1}};
    if (scene=="DragonGPIS")
        // Include the wide-distance band outside the original detail topology.
        // The world step is between that of the detail (.001) and wide (.002) fields.
        return {{"dragon",{-1.09,.001,-.83},.00125,{1709,737,1173},1,0,{.952141f,.619675f,.510577f},.085f,1}};
    if (scene=="Statue")
        // Tight world-space process boxes. Preserve the source world-space voxel pitch.
        return {{"rhino",{-.85,.01,-.9},.00294991724,{442,646,679},1,1,{.84f,.72f,.55f},.78f,0,2},
                {"bressant",{.75,.01,-.9},.0025415444,{513,749,788},1,1,{.952141f,.619675f,.510577f},.16f,1,3}};
    throw std::runtime_error("Unknown scene");
}

template<typename T> void write(std::ostream& out, const T& value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template<typename T> std::array<float,2> bakeGrid(std::ostream& out,const Domain& d,const SourceField& source,
                                                   const uint32_t* size,int channel)
{
    const size_t nx=size[0],ny=size[1],nz=size[2];
    std::vector<T> slab(nx*ny*std::min<size_t>(kSlabDepth,nz));
    std::vector<char> packed(slab.size()*sizeof(T)+BLOSC_MAX_OVERHEAD);
    float low=std::numeric_limits<float>::infinity(),high=-low;
    for (size_t first=0;first<nz;first+=kSlabDepth)
    {
        size_t rows=std::min<size_t>(kSlabDepth,nz-first)*ny;
        tbb::parallel_for(tbb::blocked_range<size_t>(0,rows,8),[&](const auto& range) {
            auto sample=source.sampler();
            for (size_t row=range.begin();row<range.end();++row)
            {
                const double y=d.lo[1]+(row%ny)*d.h,z=d.lo[2]+(first+row/ny)*d.h;
                for (size_t i=0;i<nx;++i)
                {
                    const double x=d.lo[0]+i*d.h;
                    float v=channel==0 ? sample.mean(x,y,z) : sample.kernel(x,y,z)[channel-1];
                    if (!std::isfinite(v) || (channel==0 ? std::abs(v)>65504.f : channel==1 ? v<0.f : !(v>0.f)))
                        throw std::runtime_error("Invalid grid value in "+d.name);
                    slab[row*nx+i]=T(v);
                }
            }
        });
        if (channel!=0)
        {
            const auto range=std::minmax_element(slab.begin(),slab.begin()+rows*nx);
            low=std::min(low,float(*range.first)); high=std::max(high,float(*range.second));
        }
        const int n=blosc_compress_ctx(4,BLOSC_SHUFFLE,sizeof(T),nx*rows*sizeof(T),slab.data(),packed.data(),
                                       packed.size(),"lz4",0,4);
        if (n<=0) throw std::runtime_error("Blosc compression failed");
        write(out,uint32_t(n)); out.write(packed.data(),n);
        if (channel==0 && first%128==0) std::cout<<d.name<<" "<<first<<"/"<<nz<<std::endl;
    }
    return {low,high};
}

void bake(std::ostream& out,const std::string& sourceDir,const Domain& d)
{
    std::cout<<"Reading "<<d.name<<std::endl;
    SourceField source(sourceDir,d.name);
    ObjectHeader h={};
    for (int i=0;i<3;++i)
    {
        h.origin[i]=float(d.lo[i]); h.color[i]=d.tint[i];
        h.size[0][i]=d.count[i];
        h.size[1][i]=(d.sigmaAxis<0||d.sigmaAxis==i)?d.count[i]:1;
        h.size[2][i]=(d.ellAxis<0||d.ellAxis==i)?d.count[i]:1;
    }
    h.voxelWidth=float(d.h); h.roughness=d.roughness; h.metallic=d.metallic; h.material=d.material;
    const auto pos=out.tellp(); write(out,h);
    bakeGrid<Imath::half>(out,d,source,h.size[0],0);
    const auto s=bakeGrid<float>(out,d,source,h.size[1],1);
    const auto l=bakeGrid<float>(out,d,source,h.size[2],2);
    h.minEll=l[0]; h.maxEll=l[1];
    const auto end=out.tellp(); out.seekp(pos); write(out,h); out.seekp(end);
    std::cout<<d.name<<" "<<d.count[0]<<"x"<<d.count[1]<<"x"<<d.count[2]
             <<" h="<<d.h<<" sigma ["<<s[0]<<","<<s[1]<<"] ell ["<<l[0]<<","<<l[1]<<"]"<<std::endl;
}

int main(int argc,char** argv) try
{
    if (argc!=4) throw std::runtime_error("Bake <Tungsten gpis-scenes> <scene name> <output.gpis>");
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism,12);
    openvdb::initialize();
    const std::string name=argv[2];
    const auto objects=domains(name);
    FileHeader header;
    header.objectCount=uint32_t(objects.size());
    header.groundY=name=="ChessSet"?.552179f:name=="DragonGPIS"?-.01f:0.f;
    std::ofstream out;
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.open(argv[3],std::ios::binary);
    write(out,header);
    for (const auto& obj:objects) bake(out,argv[1],obj);
    out.close();
    return 0;
}
catch(const std::exception& e)
{
    std::cerr<<e.what()<<std::endl;
    return 1;
}

