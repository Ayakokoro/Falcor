// CPU acceleration for the direct-light PBRT comparison. One BLAS per placed
// PBRT object, one compact instance array per BLAS. The PBRT camera, sampler,
// film, triangle surface interaction, lights, materials and integrator are used.
#include <pbrt/cpu/primitive.h>
#include <pbrt/materials.h>
#include <pbrt/shapes.h>
#include <pbrt/textures.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/mesh.h>
#include <embree3/rtcore.h>
#include "PbrtSceneLoader.h"
#include <cstdlib>
#include <memory>
#include <fstream>
#include <iostream>
#include <filesystem>

namespace moana {
namespace pb = pbrt;
using Vec = glm::vec3;
struct Placement {
    glm::mat4x3 m;
    glm::mat3 inverse;
    explicit Placement(const glm::mat4 &x) : m(x), inverse(glm::inverse(glm::mat3(x))) {}
    RTCRay local(const RTCRay& r) const {
        const auto o = inverse * (Vec(r.org_x,r.org_y,r.org_z) - m[3]);
        const auto d = inverse * Vec(r.dir_x,r.dir_y,r.dir_z);
        RTCRay v = r;
        v.org_x=o.x; v.org_y=o.y; v.org_z=o.z;
        v.dir_x=d.x; v.dir_y=d.y; v.dir_z=d.z;
        return v;
    }
    pb::Transform toWorld() const {
        pb::SquareMatrix<4> a, b;
        const Vec offset = -(inverse*m[3]);
        for (int y=0; y<3; ++y) {
            for (int x=0;x<3;++x) {
                a[y][x]=m[x][y];
                b[y][x]=inverse[x][y];
            }
            a[y][3]=m[3][y]; b[y][3]=offset[y];
        }
        return pb::Transform(a,b);
    }
};
struct Object {
    RTCScene scene;
    bool ocean = false;
    Vec center, half;
    std::vector<Placement> instances;
    std::vector<pb::Point3f> vertices;
    std::vector<pb::Normal3f> normals;
    std::vector<int> indices;
    std::vector<uint32_t> material;
    // The storage below is supplied by the vectors above, shared with Embree.
    pb::TriangleMesh mesh{pb::Transform(),false,{0,1,2},{{0,0,0},{1,0,0},{0,1,0}},
                          {},{},{},{},pb::Allocator()};
};

static RTCDevice device;
static RTCScene world;
static std::vector<std::unique_ptr<Object>> objects;
static std::vector<pb::Material> materials;
static pb::SimplePrimitive* marker;
static uint64_t totalTris=0, totalPlacements=0, placedTris=0, meshInstances=0;
static void check() {
    if (auto e=rtcGetDeviceError(device);e!=RTC_ERROR_NONE)
        throw std::runtime_error("Embree build error "+std::to_string(int(e)));
}

static void boundsCallback(const RTCBoundsFunctionArguments* args) {
    const auto& obj=*static_cast<const Object*>(args->geometryUserPtr);
    const auto& m=obj.instances[args->primID].m;
    const Vec c=m*glm::vec4(obj.center,1.f);
    const Vec extent=glm::abs(m[0])*obj.half.x + glm::abs(m[1])*obj.half.y + glm::abs(m[2])*obj.half.z;
    const Vec pad=2e-6f*(glm::abs(c)+glm::abs(m[3])+extent+Vec(1));
    const Vec lo=c-extent-pad, hi=c+extent+pad;
    auto &b=*args->bounds_o;
    b.lower_x=lo.x;b.lower_y=lo.y;b.lower_z=lo.z;
    b.upper_x=hi.x;b.upper_y=hi.y;b.upper_z=hi.z;
}
static void intersectCallback(const RTCIntersectFunctionNArguments* args) {
    if (args->N!=1) std::abort();
    auto& ray=*reinterpret_cast<RTCRayHit*>(args->rayhit);
    const auto& o=*static_cast<const Object*>(args->geometryUserPtr);
    RTCRayHit local{};
    local.ray=o.instances[args->primID].local(ray.ray);
    local.hit.geomID=RTC_INVALID_GEOMETRY_ID;
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    rtcIntersect1(o.scene,&ctx,&local);
    if(local.hit.geomID==RTC_INVALID_GEOMETRY_ID) return;
    ray.ray.tfar=local.ray.tfar;
    ray.hit=local.hit;
    ray.hit.geomID=args->geomID;
    ray.hit.instID[0]=args->primID;
}
static void occludedCallback(const RTCOccludedFunctionNArguments* args) {
    if (args->N!=1) std::abort();
    auto& ray=*reinterpret_cast<RTCRay*>(args->ray);
    const auto& o=*static_cast<const Object*>(args->geometryUserPtr);
    // At the final diffuse surface Falcor traces straight environment shadows.
    if (o.ocean) return;
    auto local=o.instances[args->primID].local(ray);
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    rtcOccluded1(o.scene,&ctx,&local);
    if (local.tfar<0) ray.tfar=local.tfar;
}

static void addObject(PbrtScene& db,PbrtObject& src,uint32_t matBase, bool ocean) {
    if (src.placements.empty()||src.shapes.empty()) return;
    auto ptr=std::make_unique<Object>();
    auto& obj=*ptr;
    obj.ocean=ocean;
    size_t nv=0,nt=0;
    for(auto& s:src.shapes) {
        nv+=db.geometry.meshes[s.meshID].positions.size();
        nt+=db.geometry.meshes[s.meshID].triangles.size();
    }
    if (!nt || nt>INT_MAX/3 || nv>INT_MAX) throw std::runtime_error("Unsupported mesh size");
    obj.vertices.reserve(nv+1);
    obj.normals.reserve(nv);
    obj.indices.reserve(nt*3);
    obj.material.reserve(nt);
    for (auto& s:src.shapes) {
        auto& mesh=db.geometry.meshes[s.meshID];
        auto nm=glm::transpose(glm::inverse(glm::mat3(s.transform)));
        const int start=int(obj.vertices.size());
        for (auto& v:mesh.positions) {
            auto p=s.transform*glm::vec4(v,1);
            obj.vertices.emplace_back(p.x,p.y,p.z);
        }
        for (auto& v:mesh.normals) {
            auto n=nm*v;
            obj.normals.emplace_back(n.x,n.y,n.z);
        }
        for (auto& t:mesh.triangles) {
            obj.indices.push_back(start+t.x);obj.indices.push_back(start+t.y);obj.indices.push_back(start+t.z);
        }
        obj.material.insert(obj.material.end(),mesh.triangles.size(),matBase+mesh.materialID);
        mesh=MeshGeometry{};
    }
    obj.vertices.emplace_back(0,0,0); // padding for final SIMD fetch
    obj.mesh.nVertices=int(nv);obj.mesh.nTriangles=int(nt);
    obj.mesh.p=obj.vertices.data();obj.mesh.n=obj.normals.data();obj.mesh.vertexIndices=obj.indices.data();
    obj.scene=rtcNewScene(device);
    rtcSetSceneFlags(obj.scene,RTC_SCENE_FLAG_COMPACT);
    RTCGeometry geo=rtcNewGeometry(device,RTC_GEOMETRY_TYPE_TRIANGLE);
    static_assert(sizeof(pb::Point3f)==12);
    rtcSetSharedGeometryBuffer(geo,RTC_BUFFER_TYPE_VERTEX,0,RTC_FORMAT_FLOAT3,obj.mesh.p,0,12,nv);
    rtcSetSharedGeometryBuffer(geo,RTC_BUFFER_TYPE_INDEX,0,RTC_FORMAT_UINT3,obj.mesh.vertexIndices,0,12,nt);
    rtcCommitGeometry(geo);
    rtcAttachGeometry(obj.scene,geo);
    rtcReleaseGeometry(geo);
    rtcCommitScene(obj.scene);
    check();
    RTCBounds b;
    rtcGetSceneBounds(obj.scene,&b);
    Vec lo(b.lower_x,b.lower_y,b.lower_z), hi(b.upper_x,b.upper_y,b.upper_z);
    obj.center=(lo+hi)*0.5f;
    obj.half=(hi-lo)*0.5f;
    obj.instances.reserve(src.placements.size());
    for(auto& v:src.placements) obj.instances.emplace_back(v);
    std::vector<glm::mat4>().swap(src.placements);
    RTCGeometry group=rtcNewGeometry(device,RTC_GEOMETRY_TYPE_USER);
    rtcSetGeometryUserPrimitiveCount(group,unsigned(obj.instances.size()));
    rtcSetGeometryUserData(group,&obj);
    rtcSetGeometryBoundsFunction(group,boundsCallback,nullptr);
    rtcSetGeometryIntersectFunction(group,intersectCallback);
    rtcSetGeometryOccludedFunction(group,occludedCallback);
    rtcCommitGeometry(group);
    rtcAttachGeometryByID(world,group,unsigned(objects.size()));
    rtcReleaseGeometry(group);
    check();
    totalTris+=nt; totalPlacements+=obj.instances.size();
    placedTris+=nt*obj.instances.size();
    meshInstances+=src.shapes.size()*obj.instances.size();
    objects.push_back(std::move(ptr));
}

pb::Primitive load() {
#if defined(MOANA_BATCH)
    if (marker) {
        std::cout<<"Reusing world-space Moana aggregate"<<std::endl;
        return marker;
    }
#endif
    const char* path=std::getenv("MOANA_ENTRIES");
    const char* root=std::getenv("MOANA_PBRT");
    if(!path||!root) throw std::runtime_error("Missing Moana entry list or asset root");
    std::ifstream list(path);
    if(!list)throw std::runtime_error("Could not open entry list");
    device=rtcNewDevice(nullptr);
    if (!device)throw std::runtime_error("Embree device unavailable");
    rtcSetDeviceErrorFunction(device,[](void*,RTCError error,const char* msg){
        std::cerr<<"Embree error "<<int(error)<<" "<<msg<<std::endl;
    },nullptr);
    world=rtcNewScene(device);
    std::string file;
    while(std::getline(list,file)) {
        if(file.empty())continue;
        std::cout<<"Reading "<<file<<std::endl;
        auto db=readPbrtScene(file,root,true);
        const uint32_t base=uint32_t(materials.size());
        bool ocean=false;
#if defined(MOANA_COAST)
        ocean=std::filesystem::path(file).parent_path().filename()=="osOcean";
        if (ocean) std::cout<<"PBRT water dielectric eta=1.1"<<std::endl;
#endif
        for(const auto& m:db.geometry.materials) {
            if (ocean) {
                auto smooth=new pb::FloatConstantTexture(0.f);
                materials.push_back(new pb::DielectricMaterial(
                    smooth,smooth,new pb::ConstantSpectrum(1.1f),nullptr,nullptr,true));
                continue;
            }
            auto c=glm::clamp(m.baseColor,Vec(0),Vec(1));
            auto spectrum=new pb::RGBAlbedoSpectrum(*pb::RGBColorSpace::sRGB,pb::RGB(c.x,c.y,c.z));
            materials.push_back(new pb::DiffuseMaterial(new pb::SpectrumConstantTexture(spectrum),nullptr,nullptr));
        }
        for(auto& o:db.objects) addObject(db,o,base,ocean);
        std::cout<<"Cumulative prototypes "<<objects.size()<<" triangles "<<totalTris<<" placements "<<totalPlacements
                 <<" mesh instances "<<meshInstances<<" placed triangles "<<placedTris<<std::endl;
    }
    if(objects.empty()) throw std::runtime_error("Empty scene");
    std::cout<<"Building top-level BVH"<<std::endl;
    rtcCommitScene(world);
    check();
    std::cout<<"Ready for PBRT integrator"<<std::endl;
    marker=new pb::SimplePrimitive(nullptr,nullptr);
    return marker;
}

pb::Bounds3f bounds() {
    RTCBounds b;
    rtcGetSceneBounds(world,&b);
    return pb::Bounds3f({b.lower_x,b.lower_y,b.lower_z},{b.upper_x,b.upper_y,b.upper_z});
}
static RTCRay makeRay(const pb::Ray& r,float tMax) {
    RTCRay ray{};
    ray.org_x=r.o.x;ray.org_y=r.o.y;ray.org_z=r.o.z;
    ray.dir_x=r.d.x;ray.dir_y=r.d.y;ray.dir_z=r.d.z;
    ray.tnear=0;ray.tfar=tMax;ray.mask=~0u;
    return ray;
}
bool blocked(const pb::Ray& r,float tMax) {
    auto ray=makeRay(r,tMax);
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    rtcOccluded1(world,&ctx,&ray);
    return ray.tfar<0;
}
pstd::optional<pb::ShapeIntersection> hit(const pb::Ray& r,float tMax) {
    RTCRayHit ray{};
    ray.ray=makeRay(r,tMax);
    ray.hit.geomID=RTC_INVALID_GEOMETRY_ID;
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    rtcIntersect1(world,&ctx,&ray);
    if(ray.hit.geomID==RTC_INVALID_GEOMETRY_ID)return {};
    const auto& o=*objects[ray.hit.geomID];
    const auto& inst=o.instances[ray.hit.instID[0]];
    const auto x=inst.toWorld();
    const unsigned idx=ray.hit.primID;
    const float u=ray.hit.u,v=ray.hit.v,t=ray.ray.tfar;
    auto interaction=pb::Triangle::InteractionFromIntersection(&o.mesh,idx,{1-u-v,u,v,t},r.time,x.ApplyInverse(-r.d));
    interaction.SetIntersectionProperties(materials[o.material[idx]],nullptr,nullptr,r.medium);
    return pb::ShapeIntersection{x(interaction),t};
}
} // namespace moana
