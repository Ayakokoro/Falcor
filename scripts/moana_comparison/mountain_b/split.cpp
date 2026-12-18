// isMountainB: keep unchanged cells and refit the original vegetation wherever
// a terrain triangle touches the existing M1 grid. Store the M1 leaf level only.
#include "layout.h"
#include "AnalyzePhase.h"
#include "../Source/RenderPasses/Voxelization/VoxelizationMetadata.h"
#include <atomic>
#include <future>
#include <mutex>
#include <iostream>
#include <numeric>
#include <syncstream>
#include <chrono>
#include <random>
#include <condition_variable>

using namespace std;
using namespace MountainB;
namespace vm = VisibleMaterialFile;
using P = PolygonGenerator;
constexpr unsigned threads = 26, groupSize = 128;
constexpr uint32_t none = OctreeNode::NoData;

struct Run
{
    uint32_t instance, start;
};
struct Tile
{
    ClipPhase::ClipTile info;
    uint64_t rows[8]{};
    vector<Run> runs[16];
    uint64_t cost = 0;
    void mark(int3 p) { rows[p.z & 7] |= 1ull << ((p.x & 7) + 8 * (p.y & 7)); }
    bool test(int3 p) const { return (rows[p.z & 7] >> ((p.x & 7) + 8 * (p.y & 7))) & 1; }
    bool intersects(int3 mn, int3 mx) const
    {
        auto a = glm::max(int3(0), mn - info.cell * 8), b = glm::min(int3(7), mx - info.cell * 8);
        uint64_t mask = 0x0101010101010101ull * ((2u << b.x) - (1u << a.x));
        mask &= (~0ull << (a.y * 8)) & (~0ull >> ((7 - b.y) * 8));
        for (int z = a.z; z <= b.z; z++)
            if (rows[z] & mask)
                return true;
        return false;
    }
};
struct Box
{
    float3 lo{1.e30f}, hi{-1.e30f};
    void add(float3 p)
    {
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
};
struct Stats
{
    uint64_t terrainOnly = 0, fitted = 0, polygons = 0;
    uint32_t maxPoly = 0;
};
int main(int argc, char** argv)
try
{
    require(argc == 6, "Usage: split source.pbrt assets root dest coarse|ABCDE|all");
    const auto begin = chrono::steady_clock::now();
    auto elapsed = [&] { return chrono::duration<double>(chrono::steady_clock::now() - begin).count(); };
    const string selection = argv[5];
    require(
        selection == "all" || selection == "ABCDE" ||
            any_of(std::begin(blocks), std::end(blocks), [&](auto& block) { return block.name == selection; }),
        "Invalid block selector"
    );
    // expandInstances emits object / placement / shape order after any direct shapes.
    auto pb = readPbrtScene(argv[1], argv[2], true);
    vector<uint8_t> ground(pb.geometry.instances.size(), 0);
    uint64_t groundTris = 0, vegTris = 0;
    for (auto& obj : pb.objects)
    {
        bool terrain = obj.name == "isMountainB";
        for (auto& t : obj.placements)
            for (auto& s : obj.shapes)
            {
                ground.push_back(terrain);
                (terrain ? groundTris : vegTris) += pb.geometry.meshes.at(s.meshID).triangles.size();
            }
    }
    auto scene = std::move(pb).expandInstances();
    cout << "Triangles ground " << groundTris << " vegetation " << vegTris << " mesh instances " << scene.instances.size() << " time "
         << elapsed() << endl;
    require(
        groundTris == 144020 && vegTris == 12073814568ull && scene.instances.size() == ground.size() && scene.instances.size() == 2292504,
        "Unexpected PBRT content"
    );
    for (auto& m : scene.materials)
        require(
            m.texBaseColor.empty() && m.texSpecular.empty() && m.texNormalMap.empty() && m.texMetallic.empty(),
            "Expected constant materials"
        );
    vector<Texture2D> emptyMaps(scene.materials.size());
    vector<vector<Box>> boxes(scene.meshes.size());
    for (size_t i = 0; i < boxes.size(); i++)
    {
        auto& mesh = scene.meshes[i];
        boxes[i].resize((mesh.triangles.size() + groupSize - 1) / groupSize);
        for (size_t k = 0; k < mesh.triangles.size(); k++)
        {
            auto t = mesh.triangles[k];
            for (int j = 0; j < 3; j++)
                boxes[i][k / groupSize].add(mesh.positions[t[j]]);
        }
    }
    for (int blockId : {1, 2, 3, 4, 5, 0})
    {
        const auto& block = blocks[blockId];
        const bool coarse = block.divisions == 1;

        if (selection != "all" && selection != block.name && !(selection == "ABCDE" && !coarse))
            continue;
        string output = (filesystem::path(argv[4]) / (string(block.name) + ".bin")).string();
        const string oldFile = (filesystem::path(argv[3]) / block.oldPath).string();
        if (filesystem::exists(output + ".meta"))
        {
            require(
                filesystem::is_regular_file(output) && filesystem::is_regular_file(output + ".vmat"), "Missing existing grid or material"
            );
            cout << "Existing " << output << endl;
            continue;
        }
        require(!filesystem::exists(output) && !filesystem::exists(output + ".vmat"), "Incomplete output");
        const uint32_t gd = coarse ? 10 : 13, stride = coarse ? 16 : 8;
        const int side = (1 << gd) / block.divisions;
        const uint32_t depth = bit_width(unsigned(side)) - 1, first = depth - 3;
        const int3 origin = block.index * side;
        const GridData world = worldGrid(coarse);
        cout << "Start " << block.name << " time " << elapsed() << endl;
        ifstream f(oldFile, ios::binary);
        GridData grid;
        OctreeBuilder::OctreeResult tree;
        readRaw(f, &grid, 1);
        readRaw(f, &tree.maxDepth, 1);
        require(
            tree.maxDepth == depth && grid.voxelCount == uint3(side) && grid.solidVoxelCount == block.payloads &&
                glm::all(glm::lessThan(glm::abs(grid.gridMin - world.gridMin - float3(origin) * world.voxelSize), float3(0.01f))) &&
                grid.voxelSize == world.voxelSize,
            "Unexpected MountainB layout"
        );
        tree.levelNodeCounts.resize(depth + 1);
        readRaw(f, tree.levelNodeCounts.data(), depth + 1);
        const auto& n = tree.levelNodeCounts;
        vector<uint32_t> base(depth + 2);
        partial_sum(n.begin(), n.end(), base.begin() + 1);
        require(base.back() - base[first] == grid.solidVoxelCount, "Unexpected node counts");
        auto& nodes = tree.octreeNodes;
        nodes.resize(base.back());
        readRaw(f, nodes.data(), nodes.size());
        tree.gBuffer.resize(grid.solidVoxelCount);
        readRaw(f, tree.gBuffer.data(), tree.gBuffer.size());
        f.close();
        vm::Reader materialReader(oldFile + ".vmat", uint32_t(grid.solidVoxelCount), depth, vm::fingerprint(oldFile));
        require(materialReader.header.lodLevels == 3 && !materialReader.header.maskBytes, "Expected four mask-free levels");
        cout << "Verified original v4 grid and material pair. " << elapsed() << " s" << endl;

        BakedMaterialStore changed;
        changed.reset(grid.solidVoxelCount);
        AnalyzePhase::AnalyzeContext ctx{scene, world, gd, 1024, emptyMaps, emptyMaps, emptyMaps, emptyMaps, changed};
        const auto inv = 1.f / world.voxelSize, last = ClipPhase::lastCellInterior(world);
        auto clip = [&](const auto& inst, const auto& mesh, uint id, uint k, const ClipPhase::ClipTile& tile, auto& sink)
        {
            auto tri = ClipPhase::makeTriangle(mesh, inst.transform, k, world.gridMin, inv, last);
            TriangleRef ref{inst.meshID, k, mesh.materialID, id};
            auto a = tri.calcAABBInt();
            if (a.xMin != a.xMax || a.yMin != a.yMax || a.zMin != a.zMax)
            {
                ClipPhase::clipHierarchy(ref, tri, a, int3(0), 0, gd, gd, sink, &tile);
            }
            else
            {
                int3 leaf(a.xMin, a.yMin, a.zMin);
                if (leaf / 8 != tile.cell)
                    return;
                Polygon polygon{};
                polygon.count = 3;
                copy_n(tri.vertices, 3, polygon.vertices);
                if (polygon.calcArea() > ClipPhase::MinPolygonArea)
                    sink(gd, leaf, 1, ref, tri, polygon);
            }
        };
        vector<uint8_t> keep(nodes.size(), 1);
        vector<Tile> tiles;
        const int N = side / 8;
        vector<int> lookup(size_t(N) * N * N, -1);
        auto flatten = [&](int3 cell)
        {
            auto p = cell - origin / 8;
            return p.x + N * (p.y + N * p.z);
        };
        // Clip ground only to mark dirty cells. Skip the holes already covered by A-E.
        uint64_t soilPolys = 0;
        {
            auto allInstances = std::move(scene.instances);
            scene.instances.clear();
            for (size_t i = 0; i < ground.size(); i++)
                if (ground[i])
                    scene.instances.push_back(allInstances[i]);
            auto list = SpatialClip::Job(scene, world, gd, 8, 1, {uint32_t(block.divisions), uint3(block.index)}).bin();
            tiles.reserve(list.size());
            for (auto& tile : list)
            {
                bool holes = false;
                if (coarse)
                {
                    for (auto& box : blocks)
                        if (box.divisions != 1 && tile.tile.cell / (128 / box.divisions) == box.index)
                            holes = true;
                }
                if (holes)
                    continue;
                Tile work{};
                work.info = tile.tile;
                bool used = false;
                auto sink = [&](uint32_t level, const int3& cell, uint32_t, const TriangleRef&, const Triangle&, const Polygon&)
                {
                    if (level != gd)
                        return;
                    work.mark(cell);
                    used = true;
                    soilPolys++;
                };
                for (auto& item : tile.workers[0])
                {
                    auto& inst = scene.instances[item.instance];
                    auto& mesh = scene.meshes[inst.meshID];
                    const bool whole = item.triangle == SpatialClip::WholeInstance;
                    const uint end = whole ? uint(mesh.triangles.size()) : item.triangle + 1;
                    for (uint k = whole ? 0 : item.triangle; k < end; k++)
                    {
                        clip(inst, mesh, item.instance, k, tile.tile, sink);
                    }
                }
                if (used)
                {
                    lookup.at(flatten(tile.tile.cell)) = int(tiles.size());
                    tiles.push_back(std::move(work));
                }
            }
            scene.instances = std::move(allInstances);
        }
        cout << "Ground tiles " << tiles.size() << " polygons " << soilPolys << " time " << elapsed() << endl;
        vector<future<void>> jobs;
        // Partition in the same order as the baker's clipping shards. A small
        // conservative local bound skips distant groups without dropping triangles.
        for (uint shard = 0; shard < stride; shard++)
            jobs.push_back(async(
                launch::async,
                [&, shard]
                {
                    for (uint id = shard; id < scene.instances.size(); id += stride)
                    {
                        if (ground[id])
                            continue;
                        auto& inst = scene.instances[id];
                        auto& mesh = scene.meshes[inst.meshID];
                        auto& m = inst.transform;
                        auto transform = [&](float3 a, float3 b, int3& lo, int3& hi)
                        {
                            float3 low(m[3]), high = low;
                            for (int d = 0; d < 3; d++)
                            {
                                auto p = float3(m[d]) * a[d], q = float3(m[d]) * b[d];
                                low += glm::min(p, q);
                                high += glm::max(p, q);
                            }
                            lo = glm::max(int3((low - world.gridMin) * inv - float3(.02f)), origin);
                            hi = glm::min(int3((high - world.gridMin) * inv + float3(.02f)), origin + int3(side - 1));
                            return glm::all(glm::lessThanEqual(lo, hi));
                        };
                        int3 lo, hi;
                        if (!transform(mesh.localMin, mesh.localMax, lo, hi))
                            continue;
                        auto& spans = boxes[inst.meshID];
                        for (uint g = 0; g < spans.size(); g++)
                        {
                            if (!transform(spans[g].lo, spans[g].hi, lo, hi))
                                continue;
                            auto a = lo / 8, b = hi / 8;
                            for (int z = a.z; z <= b.z; z++)
                                for (int y = a.y; y <= b.y; y++)
                                    for (int x = a.x; x <= b.x; x++)
                                    {
                                        int idx = lookup[flatten(int3(x, y, z))];
                                        if (idx >= 0 && tiles[idx].intersects(lo, hi))
                                            tiles[idx].runs[shard].push_back({id, g * groupSize});
                                    }
                        }
                    }
                }
            ));
        for (auto& job : jobs)
            job.get();
        jobs.clear();
        uint64_t total = 0;
        for (auto& t : tiles)
        {
            for (auto& a : t.runs)
                t.cost += a.size() * groupSize;
            total += t.cost;
        }
        sort(tiles.begin(), tiles.end(), [](const auto& a, const auto& b) { return a.cost > b.cost; });
        cout << "Candidates " << total << " max " << (tiles.empty() ? 0 : tiles.at(0).cost) << " time " << elapsed() << endl;

        // Randomize dense tiles to prevent a burst of large allocations. Limit
        // the concurrent candidate count, allowing one oversize tile to run alone.
        mt19937 rng(141);
        shuffle(tiles.begin(), tiles.end(), rng);
        uint64_t inFlight = 0;
        mutex memMutex;
        condition_variable ready;
        atomic<bool> failed = false;
        atomic<size_t> next = 0, done = 0;
        atomic<uint64_t> completed = 0, fitCount = 0, polyCount = 0, removed = 0;
        atomic<uint32_t> maxPolys = 0;
        auto worker = [&]()
        {
            try
            {
                BakedMaterialStore::Writer writer(changed);
                while (!failed)
                {
                    auto idx = next.fetch_add(1);
                    if (idx >= tiles.size())
                        break;
                    auto& tile = tiles[idx];
                    {
                        unique_lock lk(memMutex);
                        ready.wait(lk, [&] { return failed || inFlight == 0 || inFlight + tile.cost <= 65000000ull; });
                        if (failed)
                            return;
                        inFlight += tile.cost;
                    }
                    auto tileMin = tile.info.cell * 8;
                    vector<vector<Polygon>> buckets(512);
                    auto sink =
                        [&](uint32_t level, const int3& cell, uint32_t, const TriangleRef& ref, const Triangle& tri, const Polygon& poly)
                    {
                        if (level != gd || !tile.test(cell))
                            return;
                        auto q = cell - tileMin;
                        Polygon p = poly;
                        p.normal = {tri.TBN[0].z, tri.TBN[1].z, tri.TBN[2].z};
                        p.triRef = ref;
                        buckets[q.x + 8 * q.y + 64 * q.z].push_back(p);
                    };
                    for (auto& runs : tile.runs)
                        for (auto& item : runs)
                        {
                            auto& inst = scene.instances[item.instance];
                            auto& mesh = scene.meshes[inst.meshID];
                            const uint end = min(uint(mesh.triangles.size()), item.start + groupSize);
                            for (uint k = item.start; k < end; k++)
                            {
                                auto inds = mesh.triangles[k];
                                auto p0 = ClipPhase::localToVoxel(mesh.positions[inds.x], inst.transform, world.gridMin, inv);
                                auto p1 = ClipPhase::localToVoxel(mesh.positions[inds.y], inst.transform, world.gridMin, inv);
                                auto p2 = ClipPhase::localToVoxel(mesh.positions[inds.z], inst.transform, world.gridMin, inv);
                                int3 lo(glm::min(p0, glm::min(p1, p2)) - float3(.003f)), hi(glm::max(p0, glm::max(p1, p2)) + float3(.003f));
                                if (glm::any(glm::lessThan(hi, tileMin)) || glm::any(glm::greaterThan(lo, tileMin + int3(7))) ||
                                    !tile.intersects(lo, hi))
                                    continue;
                                clip(inst, mesh, item.instance, k, tile.info, sink);
                            }
                        }
                    Stats s;
                    for (int p = 0; p < 512; p++)
                    {
                        int3 cell = tileMin + int3(p % 8, (p / 8) % 8, p / 64);
                        if (!tile.test(cell))
                            continue;
                        auto index = tree.findNode(P::makeNodeKey(depth, cell - origin));
                        if (index == none)
                        {
                            osyncstream(cout) << "Missing ground leaf " << cell.x << " " << cell.y << " " << cell.z << endl;
                            throw runtime_error("Ground missing in old bake");
                        }
                        auto& b = buckets[p];
                        if (b.empty())
                        {
                            keep[index] = 0;
                            s.terrainOnly++;
                            continue;
                        }
                        s.polygons += b.size();
                        s.maxPoly = max(s.maxPoly, uint(b.size()));
                        AnalyzePhase::analyzeNode(tree, index, P::makeNodeKey(gd, cell), std::move(b), ctx, writer);
                        s.fitted++;
                    }
                    if (s.maxPoly)
                    {
                        auto oldMax = maxPolys.load();
                        while (oldMax < s.maxPoly && !maxPolys.compare_exchange_weak(oldMax, s.maxPoly))
                        {
                        }
                    }
                    {
                        lock_guard lk(memMutex);
                        inFlight -= tile.cost;
                    }
                    ready.notify_all();
                    fitCount += s.fitted;
                    polyCount += s.polygons;
                    removed += s.terrainOnly;
                    auto n = ++done, c = completed.fetch_add(tile.cost) + tile.cost;
                    if (n == 1 || n % 250 == 0 || n == tiles.size())
                        osyncstream(cout) << "Tiles " << n << "/" << tiles.size() << " candidates " << c << "/" << total << " fitted "
                                          << fitCount.load() << " polys " << polyCount.load() << " time " << elapsed() << endl;
                }
            }
            catch (...)
            {
                {
                    lock_guard lk(memMutex);
                    failed = true;
                }
                ready.notify_all();
                throw;
            }
        };
        for (uint j = 0; j < threads; j++)
            jobs.push_back(async(launch::async, worker));
        for (auto& j : jobs)
            j.get();
        cout << "Block " << block.name << " mixed " << fitCount << " removed " << removed << " copied " << n[depth] - fitCount - removed
             << " maxPoly " << maxPolys << endl;
        require((fitCount > 0 && removed > 0) || (string(block.name) == "E" && tiles.empty()), "Unexpected terrain count");
        // Rebuild the ancestor masks bottom-up, preserving the original BFS order.
        // Only the leaves carry payloads. A payload with no replacement in 'changed'
        // was never touched by the terrain, so its original VMAT record is reused.
        vector<uint32_t> newCounts(depth + 1);
        vector<uint32_t> remap(nodes.size(), none);
        for (int level = depth; level >= 0; level--)
        {
            for (uint idx = base[level]; idx < base[level + 1]; idx++)
            {
                auto& node = nodes[idx];
                if (level < depth)
                {
                    bool retain = false;
                    for (int child = 0; child < popcount(node.childMask); ++child)
                        retain |= keep[node.childBase + child] != 0;
                    keep[idx] = retain;
                }
                if (keep[idx])
                    newCounts[level]++;
            }
        }
        uint countKept = 0;
        for (size_t idx = 0; idx < nodes.size(); idx++)
            if (keep[idx])
                remap[idx] = countKept++;
        vector<uint32_t> srcIndex;
        vector<OctreeNode> newNodes;
        newNodes.reserve(countKept);
        for (size_t idx = 0; idx < nodes.size(); idx++)
            if (keep[idx])
            {
                const auto& old = nodes[idx];
                OctreeNode node;
                uint child = old.childBase;
                for (uint bit = 1; bit < 256; bit <<= 1)
                    if (old.childMask & bit)
                    {
                        if (keep[child])
                        {
                            if (!node.childMask)
                                node.childBase = remap[child];
                            node.childMask |= bit;
                        }
                        ++child;
                    }
                if (idx >= base[depth])
                {
                    node.dataIndex = uint(srcIndex.size());
                    srcIndex.push_back(old.dataIndex);
                }
                newNodes.push_back(node);
            }
        grid.solidVoxelCount = srcIndex.size();
        // The legacy cut grid has zero for this display-only statistic.
        if (grid.totalPolygonCount && grid.totalPolygonCount != UINT32_MAX)
        {
            require(grid.totalPolygonCount >= soilPolys, "Unexpected original polygon count");
            grid.totalPolygonCount -= uint32_t(soilPolys);
        }
        cout << "Finest only. New nodes " << newNodes.size() << ", payloads " << srcIndex.size() << ", per LOD:";
        for (int j = depth; j >= int(first); j--)
            cout << " " << newCounts[j];
        cout << endl;
        ofstream file(output, ios::binary);
        put(file, &grid, 1);
        put(file, &depth, 1);
        put(file, newCounts.data(), newCounts.size());
        put(file, newNodes.data(), newNodes.size());
        for (auto sid : srcIndex)
            put(file, &tree.gBuffer[sid], 1);
        file.close();
        require(bool(file), "Failed writing geometry");
        vector<VoxelData>().swap(tree.gBuffer);
        vm::PackedData oldMaterials = materialReader.readPacked(0, materialReader.header.nodeCount);

        auto getMaterial = [&](size_t index)
        {
            uint id = srcIndex[index];
            const auto& update = changed[id];
            const auto& old = oldMaterials.records[id];
            vm::LobeView stored{old.sourceMask, old.area, oldMaterials.lobes.data() + old.firstLobe};

            return update.sourceMask == none ? stored : update;
        };
        auto lobes = vm::writePacked(output + ".vmat", srcIndex.size(), getMaterial, depth, 0, vm::fingerprint(output), nullptr);
        cout << "Materials: " << lobes << " lobes" << endl;

        VoxelizationMetadata::Metadata meta;
        meta.maxDepth = depth;
        meta.generatedLodLevels = 0;
        meta.projectionEncoding = "octahedral";
        meta.projectionResolution = 4;
        meta.lodMode = "brute-force";
        meta.producer = "LargeSceneVoxelization";
        meta.totalNodes = newNodes.size();
        require(VoxelizationMetadata::write(output, meta), "Cannot write metadata");
        cout << "Finished " << block.name << " time " << elapsed() << endl;
    }
    cout << "Complete in " << elapsed() << " s" << endl;
}
catch (const exception& e)
{
    cerr << "Error: " << e.what() << endl;
    return 1;
}
