// Layout of the original M1 coarse grid and the five excised subtrees.
// Block coordinates are indices at the given subdivision, not voxel indices.
#pragma once

#include "PbrtSceneLoader.h"
#include "SpatialClip.h"
#include <bit>
#include <fstream>

namespace MountainB
{
inline void require(bool valid, const char* why)
{
    if (!valid)
        throw std::runtime_error(why);
}
template<class T>
void readRaw(std::ifstream& f, T* a, size_t size)
{
    if (!f.read((char*)a, sizeof(T) * size))
        throw std::runtime_error("Short input grid");
}
template<class T>
void put(std::ofstream& f, const T* a, size_t size)
{
    if (!f.write((const char*)a, sizeof(T) * size))
        throw std::runtime_error("Cannot write output");
}

struct Block
{
    const char* name;
    int divisions;
    int3 index;
    const char* oldPath;
    uint32_t payloads;
};
inline const Block blocks[] = {
    {"coarse", 1, {0, 0, 0}, "refined/M1-corner/coarse/isMountainB.bin", 6011505},
    {"A", 16, {4, 5, 14}, "refined/M1-AB/A/mountainB-A.bin", 1329548},
    {"B", 16, {5, 5, 14}, "refined/M1-AB/B/mountainB-B.bin", 2493756},
    {"C", 32, {12, 11, 29}, "refined/M1-corner/C/mountainB-C.bin", 326703},
    {"D", 64, {24, 22, 57}, "refined/M1-corner/D/mountainB-D.bin", 320808},
    {"E", 64, {24, 23, 57}, "refined/M1-corner/E/mountainB-E.bin", 80402},
};

inline GridData worldGrid(bool coarse)
{
    GridData world{};
    world.voxelCount = uint3(coarse ? 1024 : 8192);
    world.gridMin = float3(-21728.0390625f, -26817.021484375f, -70600.4140625f);
    world.voxelSize = float3(coarse ? 73.98064422607422f : 9.247580528259277f);
    return world;
}
} // namespace MountainB
