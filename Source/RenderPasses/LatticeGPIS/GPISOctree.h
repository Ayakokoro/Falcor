#pragma once
#include "Falcor.h"
#include <vector>

/** A single world-aligned octree over the currently published trilinear clipmap.
    GPU words are 0 for an unresolved leaf, 1/2 for positive/negative leaves,
    or 3 + the index of eight consecutive children in XYZ bit order. */
class GPISOctree
{
public:
    GPISOctree(int resolution, int levels);
    void recordRow(int level, Falcor::int3 absoluteNode, int count, const Falcor::float4* samples);
    bool update(const std::vector<Falcor::int3>& origins, int firstLevel, float bandSigma);
    const std::vector<uint32_t>& nodes() const { return mNodes; }

private:
    struct Brick
    {
        Falcor::int3 coordinate = Falcor::int3(-1);
        float minimum = 0.f, maximum = 0.f;
        float maskBand = -1.f;
        uint64_t positive = 0, negative = 0; // Cell bits in Morton order.
    };
    struct Level
    {
        std::vector<float> confidence; // World-indexed toroidal cache of signed distance from the band, in sigma.
        std::vector<Brick> bricks;
        Falcor::int3 lower = Falcor::int3(0), upper = Falcor::int3(0); // Window in finest-level cell coordinates.
    };

    uint32_t buildNode(Falcor::int3 p, int side, int firstLevel);
    uint32_t brickNode(int level, Falcor::int3 node, int size);
    void buildMasks(Level& level, Brick& brick);
    uint32_t maskNode(const Brick& brick, int bit, int cellCount);
    uint32_t makeBranch(const uint32_t (&children)[8]);
    size_t brickSlot(Falcor::int3 coordinate) const;

    int mResolution, mBrickSlots;
    std::vector<Level> mLevels;
    std::vector<uint32_t> mNodes;
    int mFirstLevel = -1;
    float mBand = -1.f;
};
