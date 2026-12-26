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
#include <string_view>
#if defined(MOANA_RIDGE)
#include "moana_low_growth.h"
#include "moana_ridge_colors.h"
#endif
#if defined(MOANA_WATER)
#include "moana_water_path.h"
#include "../../Source/RenderPasses/Voxelization/MoanaWater.h"
#include "../../Source/RenderPasses/Voxelization/MoanaOceanSeams.h"
#include <pbrt/util/scattering.h>
#include <array>
#include <cmath>
#endif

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
static float waterIor = 1.1f;
#if defined(MOANA_WATER)
bool waterD = false;
static float referenceDistance = MoanaWater::kDefaultDistance;
static std::vector<const Object*> waterObjects;

static void configureWater() {
    const char* flag = std::getenv("MOANA_WATER_D");
    waterD = flag && std::string_view(flag) == "1";
    if (!waterD) return;
    waterIor = MoanaWater::kIor;
    if (const char* d = std::getenv("MOANA_WATER_DISTANCE")) {
        char* end = nullptr;
        referenceDistance = std::strtof(d, &end);
        if (*end || !std::isfinite(referenceDistance) || referenceDistance <= 0.f)
            throw std::runtime_error("MOANA_WATER_DISTANCE must be positive and finite");
    }
    std::cout << "Moana water D: d0=" << referenceDistance << " T=("
              << MoanaWater::kRed << "," << MoanaWater::kGreen << "," << MoanaWater::kBlue
              << ") slope=" << MoanaWater::kNormalScale << " oriented boundaries" << std::endl;
}

// The two ocean meshes overlap. Filter by geometric winding inside Embree's
// traversal so it keeps looking for the closest valid boundary (or solid)
// with the original origin and t. RTCRay::id is user data, passed intact
// through Placement::local(). Only the enhanced ocean uses this filter.
static constexpr unsigned kSubmergedRay = 1;
static void waterBoundaryFilter(const RTCFilterFunctionNArguments* args) {
    const unsigned n = args->N;
    for (unsigned i = 0; i < n; ++i) {
        if (!args->valid[i]) continue;
        const bool submerged = RTCRayN_id(args->ray,n,i) == kSubmergedRay;
        const float dot = RTCRayN_dir_x(args->ray,n,i) * RTCHitN_Ng_x(args->hit,n,i)
                        + RTCRayN_dir_y(args->ray,n,i) * RTCHitN_Ng_y(args->hit,n,i)
                        + RTCRayN_dir_z(args->ray,n,i) * RTCHitN_Ng_z(args->hit,n,i);
        // In water only an exit counts. In air only an entry counts.
        if (RTCRayN_tfar(args->ray,n,i) <= 0.f || (submerged ? dot <= 0.f : dot >= 0.f))
            args->valid[i] = 0;
    }
}
#endif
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
#if defined(MOANA_RIDGE)
    ridge::colors.bind(db,src,unsigned(objects.size()));
#endif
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
#if defined(MOANA_WATER)
        // Stitch only the second native ocean tile, before combining its
        // vertex and triangle indices with the other meshes in the BLAS.
        if (waterD && ocean && mesh.name == "osOcean_geometry_00002.ply" &&
            mesh.positions.size() == 351831 && mesh.triangles.size() == 684416) {
            const size_t pairs = MoanaWater::stitchOuterOcean(
                mesh.positions.size(), mesh.triangles.size(),
                [&](size_t i) { return &mesh.positions[i].x; },
                [&](size_t i) {
                    const auto& t = mesh.triangles[i];
                    return std::array<uint32_t,3>{t.x,t.y,t.z};
                });
            std::cout << "Moana water D stitched vertex pairs: " << pairs << std::endl;
        }
#endif
        auto nm=glm::transpose(glm::inverse(glm::mat3(s.transform)));
        const int start=int(obj.vertices.size());
        for (auto& v:mesh.positions) {
            auto p=s.transform*glm::vec4(v,1);
            obj.vertices.emplace_back(p.x,p.y,p.z);
        }
        for (auto& v:mesh.normals) {
            auto n=nm*v;
#if defined(MOANA_WATER)
            if (waterD && ocean && obj.vertices[obj.normals.size()].y > MoanaWater::kMinHeight &&
                n.y > MoanaWater::kMinNormalY * glm::length(n)) {
                n=glm::normalize(n * Vec(MoanaWater::kNormalScale,1.f,MoanaWater::kNormalScale));
            }
#endif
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
#if defined(MOANA_WATER)
    if (waterD && ocean) rtcSetGeometryIntersectFilterFunction(geo,waterBoundaryFilter);
#endif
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
#if defined(MOANA_WATER)
    if (waterD && ocean) waterObjects.push_back(&obj);
#endif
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
#if defined(MOANA_WATER)
    configureWater();
#endif
    const char* root=std::getenv("MOANA_PBRT");
    if(!path||!root) throw std::runtime_error("Missing Moana entry list or asset root");
    std::ifstream list(path);
    if(!list)throw std::runtime_error("Could not open entry list");
#if defined(MOANA_RIDGE)
    if (auto path = std::getenv("MOANA_RIDGE_COLORS"))
        ridge::colors.load(path);
    if (const char *flag = std::getenv("MOANA_RIDGE_HEIGHT_BLEND"); flag && std::string_view(flag) == "1") {
        if (!ridge::colors.side)
            throw std::runtime_error("MOANA_RIDGE_HEIGHT_BLEND requires MOANA_RIDGE_COLORS");
        ridge::colors.heightBlend = true;
        std::cout << "Mountain B height blend: gray 0.5 at Y<=100, atlas at Y>=1000" << std::endl;
    }
    device=rtcNewDevice(std::getenv("MOANA_RIDGE_DEVICE"));
#else
    device=rtcNewDevice(nullptr);
#endif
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
        if (ocean) std::cout<<"PBRT water dielectric eta="<<waterIor<<std::endl;
#endif
        for(const auto& m:db.geometry.materials) {
            if (ocean) {
                auto smooth=new pb::FloatConstantTexture(0.f);
                materials.push_back(new pb::DielectricMaterial(
                    smooth,smooth,new pb::ConstantSpectrum(waterIor),nullptr,nullptr,true));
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
#if defined(MOANA_RIDGE)
    if (ridge::colors.side && ridge::colors.terrainID == RTC_INVALID_GEOMETRY_ID)
        throw std::runtime_error("No Mountain B object found for MOANA_RIDGE_COLORS");
    if (const char *file = std::getenv("MOANA_RIDGE_GROWTH"))
        growth::attach(device, world, file);
#endif
#if defined(MOANA_WATER)
    if (waterD && waterObjects.empty()) throw std::runtime_error("Water D requires osOcean in MOANA_ENTRIES");
#endif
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
#if defined(MOANA_WATER)
pb::SampledSpectrum WaterPath::transmittance(const pb::Ray& ray, float limit,
                                             const pb::SampledWavelengths& lambda) const {
    float length = distance;
    if (submerged) {
        // Preserve the existing opaque occlusion test. This second query only
        // traverses the water meshes and never changes the light direction.
        RTCRay shadow = makeRay(ray, limit);
        shadow.id = kSubmergedRay;
        for (const Object* o : waterObjects) {
            for (const auto& instance : o->instances) {
                RTCRayHit hit{};
                hit.ray = instance.local(shadow);
                hit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
                RTCIntersectContext ctx;
                rtcInitIntersectContext(&ctx);
                rtcIntersect1(o->scene,&ctx,&hit);
                if (hit.hit.geomID != RTC_INVALID_GEOMETRY_ID) shadow.tfar = hit.ray.tfar;
            }
        }
        length += shadow.tfar * pb::Length(ray.d);
    }
    if (length == 0.f) return pb::SampledSpectrum(1.f);
    if (!std::isfinite(length)) return pb::SampledSpectrum(0.f);
    // Evaluate the RGB Beer law for the entire optical path before converting
    // it once to PBRT's sampled spectrum, for either MIS strategy.
    float exponent = length / referenceDistance;
    pb::RGB rgb(std::pow(MoanaWater::kRed, exponent), std::pow(MoanaWater::kGreen, exponent),
                std::pow(MoanaWater::kBlue, exponent));
    return pb::RGBAlbedoSpectrum(*pb::RGBColorSpace::sRGB, rgb).Sample(lambda);
}

// Match the geometric hemisphere safeguards in Ocean.slang. The specular
// branch must stay on its original side, and the refracted ray must cross.
static void checkWaterNormal(pb::SurfaceInteraction& si, const RTCHit& hit) {
    // PBRT may orient the geometric normal to the interpolated one. For a
    // water boundary the geometric normal must instead determine the side.
    si.n = pb::Normalize(pb::Normal3f(hit.Ng_x,hit.Ng_y,hit.Ng_z));
    si.shading.n = pb::FaceForward(si.shading.n,si.n);
    const pb::Vector3f wo = pb::Normalize(si.wo);
    const auto ns = si.shading.n;
    const auto ng = pb::FaceForward(si.n,wo);
    pb::Vector3f wt;
    if (pb::Dot(wo,ns) * pb::Dot(wo,si.n) <= 0.f ||
        pb::Dot(ng,pb::Reflect(wo,pb::Vector3f(ns))) <= 0.f ||
        (pb::Refract(wo,ns,waterIor,nullptr,&wt) && pb::Dot(ng,wt) >= 0.f)) {
        pb::Vector3f s,t;
        pb::CoordinateSystem(pb::Vector3f(si.n), &s, &t);
        si.SetShadingGeometry(si.n,s,t,{}, {},false);
    }
}
#endif
bool blocked(const pb::Ray& r,float tMax) {
    auto ray=makeRay(r,tMax);
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    rtcOccluded1(world,&ctx,&ray);
    return ray.tfar<0;
}
pstd::optional<pb::ShapeIntersection> hit(const pb::Ray& r,float tMax,bool submerged=false) {
    RTCRayHit ray{};
    ray.ray=makeRay(r,tMax);
#if defined(MOANA_WATER)
    if (submerged) ray.ray.id = kSubmergedRay;
#endif
    ray.hit.geomID=RTC_INVALID_GEOMETRY_ID;
    RTCIntersectContext ctx;
    rtcInitIntersectContext(&ctx);
    rtcIntersect1(world,&ctx,&ray);
    if(ray.hit.geomID==RTC_INVALID_GEOMETRY_ID)return {};
#if defined(MOANA_RIDGE)
    if (ray.hit.geomID == growth::id)
        return growth::interact(r, ray);
#endif
    const auto& o=*objects[ray.hit.geomID];
    const auto& inst=o.instances[ray.hit.instID[0]];
    const auto x=inst.toWorld();
    const unsigned idx=ray.hit.primID;
    const float u=ray.hit.u,v=ray.hit.v,t=ray.ray.tfar;
    auto interaction=pb::Triangle::InteractionFromIntersection(&o.mesh,idx,{1-u-v,u,v,t},r.time,x.ApplyInverse(-r.d));
#if defined(MOANA_WATER)
    if (waterD && o.ocean) checkWaterNormal(interaction,ray.hit);
#endif
    pb::Material material = materials[o.material[idx]];
#if defined(MOANA_RIDGE)
    if (ray.hit.geomID == ridge::colors.terrainID) {
        // Transform the barycentric surface hit, including the instance placement.
        material = ridge::colors.diffuse(idx,u,v,x(interaction.p()).y);
    }
#endif
    interaction.SetIntersectionProperties(material,nullptr,nullptr,r.medium);
    return pb::ShapeIntersection{x(interaction),t};
}
} // namespace moana
