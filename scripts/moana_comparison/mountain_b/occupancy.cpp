// Reclip the complete PBRT scenes, without using old voxel payloads, triangle
// groups or dirty masks. Emit separate Morton key lists for validation.
#include "layout.h"
#include <atomic>
#include <chrono>
#include <future>
#include <immintrin.h>
#include <iostream>
#include <syncstream>

using namespace std;
using namespace MountainB;

struct Set
{
    int3 offset;
    int edge;
    vector<uint64_t> occ, neutral, land;
    string label;
    Set(const Block& b) : label(b.name)
    {
        edge = b.divisions == 1 ? 1024 : 8192 / b.divisions;
        offset = b.index * edge;
        size_t len = size_t(edge) * edge * edge / 64;
        occ.resize(len);
        neutral.resize(len);
        land.resize(len);
    }
    bool contains(int3 p) const { return glm::all(glm::lessThan(uint3(p - offset), uint3(edge))); }
    static uint32_t morton(int3 p) { return _pdep_u32(p.x, 0x09249249) | _pdep_u32(p.y, 0x12492492) | _pdep_u32(p.z, 0x24924924); }
    void add(int3 p, bool isGray, bool terrain)
    {
        auto code = morton(p - offset);
        auto set = [&](auto& a)
        {
            auto x = atomic_ref<uint64_t>(a[code / 64]);
            auto bit = 1ull << (code % 64);
            if (!(x.load(memory_order_relaxed) & bit))
                x.fetch_or(bit, memory_order_relaxed);
        };
        if (terrain)
            set(land);
        else
        {
            set(occ);
            if (isGray)
                set(neutral);
        }
    }
    void save(filesystem::path out, string suffix, const vector<uint64_t>& a)
    {
        vector<uint32_t> indices;
        for (uint i = 0; i < a.size(); i++)
            for (auto b = a[i]; b; b &= b - 1)
                indices.push_back(64 * i + countr_zero(b));
        ofstream f(out / (label + suffix), ios::binary);
        put(f, indices.data(), indices.size());
        cout << " " << suffix << "=" << indices.size();
    }
    void save(filesystem::path out)
    {
        cout << label;
        save(out, ".veg", occ);
        save(out, ".gray", neutral);
        save(out, ".terrain", land);
        cout << endl;
    }
};
int main(int argc, char** argv)
try
{
    require(argc == 5, "occupancy vegetationSource oldSource assets output");
    auto start = chrono::steady_clock::now();
    auto seconds = [&] { return chrono::duration<double>(chrono::steady_clock::now() - start).count(); };
    auto plant = readPbrtScene(argv[1], argv[3], true);
    uint64_t plants = 0, tris = 0, gray = 0;
    for (const auto& obj : plant.objects)
        if (!obj.placements.empty() && !obj.shapes.empty())
        {
            require(obj.name != "isMountainB", "Terrain in new plant file");
            plants += obj.placements.size();
            uint64_t countGray = 0;
            for (auto s : obj.shapes)
            {
                auto& m = plant.geometry.meshes[s.meshID];
                tris += obj.placements.size() * m.triangles.size();
                if (plant.geometry.materials.at(m.materialID).baseColor == float3(.5f))
                    countGray += obj.placements.size() * m.triangles.size();
            }
            if (countGray)
                cout << "gray " << obj.name << " " << countGray << endl;
            gray += countGray;
        }
    cout << "Plant objects " << plants << " triangles " << tris << " gray " << gray << endl;
    require(plants == 1134501 && tris == 12073814568ull && gray == 842540, "Unexpected placements or materials");
    auto scene = std::move(plant).expandInstances();
    auto ground = readPbrtScene(argv[2], argv[3], true);
    for (auto& obj : ground.objects)
        if (obj.name != "isMountainB")
            obj.placements.clear();
    auto terrain = std::move(ground).expandInstances();
    require(terrain.instances.size() == 6, "Expected 6 soil surfaces");
    for (bool coarse : {false, true})
    {
        const int d = coarse ? 10 : 13;
        const GridData world = worldGrid(coarse);
        const auto last = ClipPhase::lastCellInterior(world), inv = 1.f / world.voxelSize;
        vector<Set> sets;
        for (auto& b : blocks)
            if (coarse == (b.divisions == 1))
                sets.emplace_back(b);
        auto run = [&](const InstancedScene& s, bool land)
        {
            atomic<uint> next = 0;
            vector<future<void>> jobs;
            for (int j = 0; j < 7; j++)
                jobs.push_back(async(
                    launch::async,
                    [&]
                    {
                        while (1)
                        {
                            uint id = next.fetch_add(1);
                            if (id >= s.instances.size())
                                break;
                            const auto& inst = s.instances[id];
                            const auto& m = s.meshes.at(inst.meshID);
                            bool isGray = s.materials.at(m.materialID).baseColor == float3(.5f);
                            if (!coarse)
                            {
                                float3 lo(1e30f), hi(-1e30f);
                                for (int i = 0; i < 8; i++)
                                {
                                    float3 p;
                                    for (int a = 0; a < 3; a++)
                                        p[a] = ((i >> a) & 1) ? m.localMax[a] : m.localMin[a];
                                    auto pt = ClipPhase::localToVoxel(p, inst.transform, world.gridMin, inv);
                                    lo = glm::min(lo, pt);
                                    hi = glm::max(hi, pt);
                                }
                                bool near = false;
                                for (auto& b : sets)
                                    if (glm::all(glm::lessThan(lo, float3(b.offset) + float3(b.edge + .1f))) &&
                                        glm::all(glm::greaterThan(hi, float3(b.offset) - float3(.1f))))
                                        near = true;
                                if (!near)
                                    continue;
                            }
                            uint32_t lastCode = UINT32_MAX; // within a single mesh, with a fixed material
                            auto sink = [&](uint lev, const int3& p, uint, const TriangleRef&, const Triangle&, const Polygon&)
                            {
                                if (lev != d)
                                    return;
                                if (coarse)
                                {
                                    const auto code = Set::morton(p);
                                    if (code == lastCode)
                                        return;
                                    lastCode = code;
                                    for (const auto& b : blocks)
                                        if (b.divisions > 1 && p / (1024 / b.divisions) == b.index)
                                            return;
                                    sets[0].add(p, isGray, land);
                                }
                                else
                                    for (auto& b : sets)
                                        if (b.contains(p))
                                            b.add(p, isGray, land);
                            };
                            for (uint k = 0; k < m.triangles.size(); k++)
                            {
                                auto tri = ClipPhase::makeTriangle(m, inst.transform, k, world.gridMin, inv, last);
                                TriangleRef ref{inst.meshID, k, m.materialID, id};
                                const auto a = tri.calcAABBInt();
                                if (a.xMin != a.xMax || a.yMin != a.yMax || a.zMin != a.zMax)
                                {
                                    ClipPhase::clipHierarchy(ref, tri, a, int3(0), 0, d, d, sink);
                                }
                                else
                                {
                                    Polygon p{};
                                    p.count = 3;
                                    copy_n(tri.vertices, 3, p.vertices);
                                    if (p.calcArea() > ClipPhase::MinPolygonArea)
                                        sink(d, int3(a.xMin, a.yMin, a.zMin), 1, ref, tri, p);
                                }
                            }
                            if (id % 250000 == 0)
                                osyncstream(cout)
                                    << "grid " << d << " instance " << id << " / " << s.instances.size() << " time " << seconds() << endl;
                        }
                    }
                ));
            for (auto& j : jobs)
                j.get();
        };
        run(terrain, true);
        run(scene, false);
        for (auto& b : sets)
            b.save(argv[4]);
        cout << "Verified inputs level " << d << " time " << seconds() << endl;
    }
}
catch (const exception& e)
{
    cerr << e.what() << endl;
    return 1;
}
