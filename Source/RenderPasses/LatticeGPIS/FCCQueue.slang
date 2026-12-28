#ifndef FCC_QUEUE_SLANG
#define FCC_QUEUE_SLANG

// Stream 0 contains continuation rays, stream 1 contains shadow rays.
// Each stream has at most one ray per pixel and owns N queue slots.
static const uint kFccBinCount = 8192u;
RWStructuredBuffer<uint> gFccHistogram; // Two consecutive arrays of kFccBinCount counts, then offsets.
RWStructuredBuffer<uint4> gFccRanks;    // Per pixel: (key + 1, rank) for each stream, zero key means absent.
RWStructuredBuffer<uint> gFccQueue;     // Pixel IDs, followed by the two lengths at 2*N and 2*N + 1.

uint2 fccEnqueue(uint key, uint stream)
{
    uint rank;
    InterlockedAdd(gFccHistogram[stream * kFccBinCount + key], 1u, rank);
    return uint2(key + 1u, rank);
}

#endif
