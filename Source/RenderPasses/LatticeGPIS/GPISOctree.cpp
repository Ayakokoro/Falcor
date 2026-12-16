#include "GPISOctree.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

using namespace Falcor;

namespace
{
constexpr int kBrick = 4;

// A slightly broader band than the shader's 1e-5 relative margin also covers
// the rounding of this precalculated ratio. A zero-variance node has fixed sign.
float signedConfidence(float mu, float sigma)
{
    if (sigma > 0.f) return float((1.0 - 1.1e-5) * double(mu) / double(sigma));
    if (mu == 0.f) return 0.f;
    return std::copysign(std::numeric_limits<float>::infinity(), mu);
}

int3 childOffset(int child)
{
    return int3(child & 1, (child >> 1) & 1, child >> 2);
}

int cellBit(int x, int y, int z)
{
    return (x & 1) | ((y & 1) << 1) | ((z & 1) << 2) | ((x & 2) << 2) | ((y & 2) << 3) | ((z & 2) << 4);
}
}

GPISOctree::GPISOctree(int resolution, int levels)
    : mResolution(resolution), mBrickSlots((resolution - 1) / kBrick + 3), mLevels(levels)
{
    mNodes.push_back(0);
}

size_t GPISOctree::brickSlot(int3 coordinate) const
{
    const int3 slot = coordinate % int3(mBrickSlots);
    return slot.x + mBrickSlots * (slot.y + mBrickSlots * slot.z);
}

void GPISOctree::recordRow(int index, int3 node, int count, const float4* samples)
{
    Level& level = mLevels[index];
    if (level.confidence.empty())
    {
        level.bricks.resize(size_t(mBrickSlots) * mBrickSlots * mBrickSlots);
        level.confidence.resize(size_t(mResolution) * mResolution * mResolution);
    }
    // The source sampler is static. World coordinates modulo N preserve all
    // overlapping nodes when the sampling window moves, independently of atlas layout.
    std::array<float, 129> row;
    const int3 slot = node % int3(mResolution);
    float* dst = level.confidence.data() + mResolution * (slot.y + mResolution * slot.z);
    int xSlot = slot.x;
    for (int i = 0; i < count; ++i)
    {
        dst[xSlot] = row[i] = signedConfidence(samples[i].x, samples[i].y);
        if (++xSlot == mResolution) xSlot = 0;
    }

    // On a common face a sample contributes to both bricks (four on an edge,
    // eight at a corner). Aggregate a whole X run before touching Y/Z neighbors.
    int3 first = max(node - 1, int3(0)) / kBrick;
    int3 last = (node + int3(count - 1, 0, 0)) / kBrick;
    for (int bx = first.x; bx <= last.x; ++bx)
    {
        const int lo = std::max(0, bx * kBrick - node.x);
        const int hi = std::min(count - 1, (bx + 1) * kBrick - node.x);
        float minimum = row[lo], maximum = minimum;
        for (int i = lo + 1; i <= hi; ++i)
        {
            minimum = std::min(minimum, row[i]);
            maximum = std::max(maximum, row[i]);
        }
        for (int bz = first.z; bz <= last.z; ++bz)
        for (int by = first.y; by <= last.y; ++by)
        {
            const int3 coordinate(bx, by, bz);
            Brick& brick = level.bricks[brickSlot(coordinate)];
            if (any(brick.coordinate != coordinate))
            {
                brick.coordinate = coordinate;
                brick.minimum = minimum;
                brick.maximum = maximum;
            }
            else
            {
                brick.minimum = std::min(brick.minimum, minimum);
                brick.maximum = std::max(brick.maximum, maximum);
            }
            brick.maskBand = -1.f;
        }
    }
}

void GPISOctree::buildMasks(Level& level, Brick& brick)
{
    // Mixed bricks may still contain entire empty octants or individual empty
    // cells. Recover their signs from ALL eight corners; their common corners
    // are fetched just once from the ring per threshold or dirty-brick change.
    const int3 origin = kBrick * brick.coordinate;
    uint8_t signs[5][5][5];
    for (int z = 0; z <= kBrick; ++z)
    for (int y = 0; y <= kBrick; ++y)
    {
        const int yz = (origin.y + y) % mResolution + mResolution * ((origin.z + z) % mResolution);
        const float* row = level.confidence.data() + yz * mResolution;
        for (int x = 0; x <= kBrick; ++x)
        {
            const float value = row[(origin.x + x) % mResolution];
            signs[z][y][x] = value > mBand ? 1 : (value < -mBand ? 2 : 0);
        }
    }
    brick.positive = brick.negative = 0;
    for (int z = 0; z < kBrick; ++z)
    for (int y = 0; y < kBrick; ++y)
    for (int x = 0; x < kBrick; ++x)
    {
        int sign = signs[z][y][x] & signs[z][y][x+1] & signs[z][y+1][x] & signs[z][y+1][x+1] &
                   signs[z+1][y][x] & signs[z+1][y][x+1] & signs[z+1][y+1][x] & signs[z+1][y+1][x+1];
        uint64_t bit = uint64_t(1) << cellBit(x,y,z);
        if (sign == 1) brick.positive |= bit;
        if (sign == 2) brick.negative |= bit;
    }
    brick.maskBand = mBand;
}

uint32_t GPISOctree::makeBranch(std::vector<uint32_t>& nodes, const uint32_t (&children)[8])
{
    if (children[0] <= 2 && std::all_of(children + 1, children + 8, [&](uint32_t v) { return v == children[0]; }))
        return children[0];
    const uint32_t base = uint32_t(nodes.size());
    nodes.insert(nodes.end(), children, children + 8);
    return base + 3;
}

int4 GPISOctree::appendGrid(int3 cells, const std::vector<uint32_t>& signs,
                            std::vector<uint32_t>& nodes, std::vector<uint32_t>& entries, std::vector<uint4>& mixedBricks)
{
    const int3 blocks = (cells + 7) / 8;
    FALCOR_CHECK(signs.size() == size_t(blocks.x) * blocks.y * blocks.z, "Invalid GPIS octree brick count.");
    int rootShift = 4;
    while (any(cells > int3(1 << rootShift))) ++rootShift;

    // Only visit the real rectangular extent of the virtual power-of-two
    // cube. Missing octants can inherit child zero when coalescing leaves.
    const auto build = [&](auto&& self, int3 p, int shift) -> uint32_t
    {
        uint32_t children[8] = {};
        if (shift == 3)
        {
            const int3 b = p / 8;
            uint32_t mask = signs[b.x + blocks.x * (b.y + blocks.y * b.z)];
            for (int i = 0; i < 8; ++i)
            {
                const int3 q = p + kBrick * childOffset(i);
                if (any(q >= cells))
                {
                    children[i] = children[0];
                    continue;
                }
                children[i] = (mask >> (2 * i)) & 3u;
                if (children[i] == 3u)
                {
                    // The last two octree levels fit in 64 two-bit cell signs.
                    // Their addresses are absolute, even for a second object.
                    const uint32_t base = uint32_t(nodes.size());
                    children[i] = base + 3u;
                    mixedBricks.emplace_back(uint3(q), base);
                    nodes.resize(nodes.size() + 4);
                }
            }
        }
        else
        {
            for (int i = 0; i < 8; ++i)
            {
                const int3 q = p + (1 << (shift - 1)) * childOffset(i);
                children[i] = any(q >= cells) ? children[0] : self(self, q, shift - 1);
            }
        }
        return makeBranch(nodes, children);
    };
    const uint32_t root = build(build, int3(0), rootShift);
    nodes.push_back(root);
    FALCOR_CHECK(nodes.size() + 3 <= (std::numeric_limits<uint32_t>::max() >> 5), "GPIS octree exceeds packed entry range.");

    // Cache the path down to 16-cell tiles. Two reads reach a 4-cell brick.
    // Only a mixed brick needs one more read for both finer levels.
    const int3 tiles = (cells + 15) / 16;
    const int base = int(entries.size());
    for (int z = 0; z < tiles.z; ++z)
    for (int y = 0; y < tiles.y; ++y)
    for (int x = 0; x < tiles.x; ++x)
    {
        uint32_t word = root;
        int shift = rootShift;
        while (word >= 3 && shift > 4)
        {
            --shift;
            const int bit = shift - 4;
            int child = ((x >> bit) & 1) | (((y >> bit) & 1) << 1) | (((z >> bit) & 1) << 2);
            word = nodes[word - 3 + child];
        }
        entries.push_back((word << 5) | uint32_t(shift));
    }
    return int4(tiles, base);
}

uint32_t GPISOctree::maskNode(const Brick& brick, int bit, int cellCount)
{
    const uint64_t mask = cellCount == 64 ? ~uint64_t(0) : ((uint64_t(1) << cellCount) - 1) << bit;
    if ((brick.positive & mask) == mask) return 1;
    if ((brick.negative & mask) == mask) return 2;
    if (((brick.positive | brick.negative) & mask) == 0) return 0;
    uint32_t children[8];
    const int childCount = cellCount / 8;
    for (int i = 0; i < 8; ++i) children[i] = maskNode(brick, bit + i * childCount, childCount);
    return makeBranch(mNodes, children);
}

uint32_t GPISOctree::brickNode(int index, int3 node, int size)
{
    Level& level = mLevels[index];
    const int3 coordinate = node / kBrick;
    Brick& brick = level.bricks[brickSlot(coordinate)];
    if (any(coordinate != brick.coordinate)) return 0;
    if (brick.minimum > mBand) return 1;
    if (brick.maximum < -mBand) return 2;
    if (brick.minimum >= -mBand && brick.maximum <= mBand) return 0;
    if (brick.maskBand != mBand) buildMasks(level, brick);
    const int3 offset = node - coordinate * kBrick;
    return maskNode(brick, cellBit(offset.x, offset.y, offset.z), size * size * size);
}

uint32_t GPISOctree::buildNode(int3 p, int side, int firstLevel)
{
    const int coarsest = int(mLevels.size()) - 1;
    for (int i = firstLevel; i <= coarsest; ++i)
    {
        const Level& level = mLevels[i];
        const int3 end = p + side;
        if (any(end <= level.lower) || any(p >= level.upper)) continue;
        const int scale = 1 << i;
        const bool inside = all(p >= level.lower) && all(end <= level.upper);
        if (inside && side <= kBrick * scale)
        {
            // At a transition face the shader resamples the parent. Mark the
            // affected cells unresolved unless their actual corners are known.
            const bool seam = i != coarsest && (any(p < level.lower + scale) || any(end > level.upper - scale));
            if (!seam) return brickNode(i, p / scale, std::max(1, side / scale));
            if (side <= scale) return 0;
        }
        const int half = side / 2;
        uint32_t children[8];
        for (int child = 0; child < 8; ++child)
            children[child] = buildNode(p + half * childOffset(child), half, i);
        return makeBranch(mNodes, children);
    }
    return 0;
}

bool GPISOctree::update(const std::vector<int3>& origins, int firstLevel, float bandSigma)
{
    bool changed = firstLevel != mFirstLevel || bandSigma != mBand;
    for (int i = firstLevel; i < int(mLevels.size()); ++i)
    {
        Level& level = mLevels[i];
        const int scale = 1 << i;
        const int3 lower = origins[i] * scale;
        changed |= any(lower != level.lower);
        level.lower = lower;
        level.upper = lower + (mResolution - 1) * scale;
    }
    if (!changed) return false;
    // A failed allocation while constructing child runs must retry this layout.
    // A partially encoded tree is never returned to the upload caller.
    mFirstLevel = -1;
    mBand = bandSigma;
    mNodes.resize(1);
    mNodes[0] = bandSigma > 0.f ? buildNode(int3(0), (mResolution - 1) << (mLevels.size() - 1), firstLevel) : 0;
    mFirstLevel = firstLevel;
    return true;
}
