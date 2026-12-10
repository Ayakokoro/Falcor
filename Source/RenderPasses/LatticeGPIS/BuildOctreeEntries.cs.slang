// Cache the path from the scene root down to each visible level's world-aligned
// 4-cell tiles. A homogeneous ancestor retains its original, larger exit box.
StructuredBuffer<uint> gNodes;
RWStructuredBuffer<uint> gEntries;
uniform uint gResolution, gLevelCount, gFirstLevel;
uniform int4 gOrigins[12];

[numthreads(4, 4, 4)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint tiles = (gResolution - 1u) / 4u + 1u;
    uint level = gFirstLevel + id.z / tiles;
    if (id.x >= tiles || id.y >= tiles || level >= gLevelCount) return;
    uint3 tile = uint3(id.xy, id.z % tiles);
    uint3 cell = ((uint3(gOrigins[level].xyz) >> 2) + tile) << 2;
    uint exponent = uint(firstbithigh(gResolution - 1u)) + gLevelCount - 1u - level;
    // The extra slot covers windows starting partway through a tile. Some
    // aligned windows leave it unused at the outer edge of the root.
    cell = min(cell, uint3((1u << exponent) - 1u));
    uint word = gNodes[0];
    [loop] while (word >= 3u && exponent > 2u)
    {
        --exponent;
        uint3 octant = (cell >> exponent) & 1u;
        word = gNodes[word - 3u + octant.x + 2u * octant.y + 4u * octant.z];
    }
    uint address = tile.x + tiles * (tile.y + tiles * (tile.z + tiles * level));
    gEntries[address] = (word << 5) | exponent;
}
