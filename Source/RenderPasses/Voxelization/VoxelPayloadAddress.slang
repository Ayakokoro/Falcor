#pragma once

// Split descriptors are in prototype order and elements in resident payload order.
struct VoxelPayloadAddress
{
    uint bufferIndex;
    uint localIndex;

    // Same order as the original global index, including across a split boundary.
    bool atOrBefore(VoxelPayloadAddress other)
    {
        return bufferIndex < other.bufferIndex ||
               (bufferIndex == other.bufferIndex && localIndex <= other.localIndex);
    }
};

uint globalPayloadIndex(VoxelPayloadAddress address)
{
    return (address.bufferIndex == 0 ? 0u : gbSplits[address.bufferIndex - 1]) + address.localIndex;
}

VoxelPayloadAddress resolveGlobalPayload(uint globalIndex)
{
    uint first = 0;
    uint last = RAY_MARCHING_BUFFER_COUNT - 1;
    // Upper bound on exclusive ends also skips any empty splits.
    while (first < last)
    {
        uint mid = first + (last - first) / 2;
        if (globalIndex < gbSplits[mid]) last = mid;
        else first = mid + 1;
    }
    uint base = first == 0 ? 0u : gbSplits[first - 1];
    return { first, globalIndex - base };
}
