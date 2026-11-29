#include "VisibleBakeShared.slang"

RWStructuredBuffer<double> maskCDF;
RWStructuredBuffer<uint> maskWords;

// One group owns one complete node. Each 32-lane block checks consecutive
// sample attempts for one original lobe. Its leader assigns accepted bits in
// attempt order, preserving sample identities across directions and schedules.
static const uint groupSize = 256;
static const uint attemptsPerBlock = 32;
static const uint attemptsPerSample = 256;
static const uint directionCount = 16;
static const uint maskRecordWords = 21;

groupshared uint eligible[16384 / 32];
groupshared uint sourceBits, unfinished;
groupshared double totalArea[8];
groupshared uint frontDirections[8], accepted[8], attempted[8];
groupshared uint signatures[groupSize];
groupshared uint lobeMasks[8][directionCount];

// The CPU always draws three random numbers per attempt, including rejects.
// Indexing the Weyl sequence directly gives the same stream on every lane.
double uniformSample(uint seed, uint draw)
{
    uint x = seed + 0x9e3779b9u * (draw + 1);
    x = (x ^ (x >> 16)) * 0x21f0aaadu;
    x = (x ^ (x >> 15)) * 0x735a2d97u;
    x ^= x >> 15;
    return (double(x) + 0.5L) * (1.0L / 4294967296.0L);
}

float barycentricRoot(double u)
{
    // DXIL has a float sqrt. One residual correction gives the CPU's
    // float(sqrt(double(u))) rounding without requiring a double sqrt opcode.
    float root = sqrt(float(u));
    precise double residual = u - double(root) * double(root);
    return float(double(root) + residual * double(0.5f / root));
}

float maskEdge(float2 a, float2 b, float2 p)
{
    return (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x);
}

bool maskVisible(uint nodeIndex, uint dir, float3 relative, uint sourcePolygon)
{
    VisibleView view = maskView(dir);
    float2 p = float2(dot(relative, view.u), dot(relative, view.w));
    int2 pixel = int2(floor((p + 1.0f) * 32.0f));
    if (any(pixel < 0) || any(pixel >= 64)) return false;

    uint address = depthMapOffset(nodeIndex - nodeBase, dir) + uint(pixel.y * 64 + pixel.x);
    uint2 nearest = depthOwners[address];
    if (nearest.y == 0xffffffffu || nearest.y == sourcePolygon) return true;

    ProjectionPolygon occluder = polygons[nodes[nodeIndex].offset + nearest.y];
    float3 normal = occluder.normalArea.xyz;
    float nd = dot(normal, view.direction);
    if (abs(nd) < 1e-6f) return true;
    float2 texel = -1.0f + (float2(pixel) + 0.5f) / 32.0f;
    float3 offset = (p.x - texel.x) * view.u + (p.y - texel.y) * view.w;
    float depth = asfloat(nearest.x) + dot(normal, offset) / nd;
    if (-dot(relative, view.direction) <= depth + 1e-5f) return true;

    // A polygon owning a texel center may not cover the query itself.
    float2 a = float2(dot(occluder.vertices[0].xyz, view.u), dot(occluder.vertices[0].xyz, view.w));
    float2 b = float2(dot(occluder.vertices[1].xyz, view.u), dot(occluder.vertices[1].xyz, view.w));
    for (uint i = 2; i < occluder.vertexCount; ++i)
    {
        float2 c = float2(dot(occluder.vertices[i].xyz, view.u), dot(occluder.vertices[i].xyz, view.w));
        float3 e = float3(maskEdge(a, b, p), maskEdge(b, c, p), maskEdge(c, a, p));
        if (!(any(e < -1e-6f) && any(e > 1e-6f))) return false;
        b = c;
    }
    return true;
}

uint sampleSignature(uint nodeIndex, uint original, uint attempt)
{
    VisibleNode node = nodes[nodeIndex];
    uint start = 8 * node.offset + original * node.count;
    uint seed = node.seed ^ (0x85ebca6bu * (original + 1));
    double target = uniformSample(seed, 3 * attempt) * totalArea[original];
    uint low = 0, high = node.count;
    while (low < high)
    {
        uint mid = low + (high - low) / 2;
        if (maskCDF[start + mid] < target) low = mid + 1;
        else high = mid;
    }
    uint source = surfaces[node.offset + low].sortedIndex;
    uint polyIndex = node.offset + source;
    ProjectionPolygon polygon = polygons[polyIndex];
    float4 fanAreas = surfaces[polyIndex].fanAreas;
    double localArea = target - (low == 0 ? 0.0L : maskCDF[start + low - 1]);
    uint fan = 1;
    while (fan + 2 < polygon.vertexCount && localArea >= double(fanAreas[fan - 1]))
    {
        localArea -= double(fanAreas[fan - 1]);
        ++fan;
    }
    float root = barycentricRoot(uniformSample(seed, 3 * attempt + 1));
    float v = float(uniformSample(seed, 3 * attempt + 2));
    // Match the reference's interpolation in absolute grid coordinates before
    // subtracting the cell center; cancellation affects texels on large grids.
    float3 center = node.cellCenter.xyz;
    precise float3 a = polygon.vertices[0].xyz + center;
    precise float3 b = polygon.vertices[fan].xyz + center;
    precise float3 c = polygon.vertices[fan + 1].xyz + center;
    precise float middle = mad(-root, v, root);
    precise float3 point = mad(root * v, c, mad(1.0f - root, a, middle * b));
    float3 relative = point - center;
    uint signature = 0;
    for (uint d = 0; d < directionCount; ++d)
        if (maskVisible(nodeIndex, d, relative, source)) signature |= 1u << d;
    return signature;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bakeMask(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    uint nodeIndex = nodeBase + group.x;
    VisibleNode node = nodes[nodeIndex];
    uint original = lane / attemptsPerBlock;
    uint row = lane % attemptsPerBlock;
    uint outputBase = nodeIndex * maskRecordWords;
    if (lane == 0)
    {
        uint bits = 0;
        for (uint k = 0; k < 8; ++k)
        {
            uint i = nodeIndex * 90 + 11 * k;
            float3 n = asfloat(uint3(materialWords[i + 1], materialWords[i + 2], materialWords[i + 3]));
            if (asfloat(materialWords[i]) > 0.0f && dot(n, n) > 0.0f) bits |= 1u << k;
        }
        sourceBits = bits;
        unfinished = bits;
    }
    for (uint w = lane; w < (node.count + 31) / 32; w += groupSize) eligible[w] = 0;
    if (row < directionCount) lobeMasks[original][row] = 0;
    if (row == 0)
    {
        accepted[original] = 0;
        attempted[original] = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (sourceBits == 0)
    {
        if (lane < maskRecordWords) maskWords[outputBase + lane] = 0;
        return;
    }

    uint previous = 0xffffffffu;
    for (uint p = lane; p < directionCount * 4096; p += groupSize)
    {
        uint owner = depthOwners[group.x * directionCount * visiblePixels + p].y;
        if (owner != previous && owner != 0xffffffffu)
            InterlockedOr(eligible[owner / 32], 1u << (owner % 32));
        previous = owner;
    }
    GroupMemoryBarrierWithGroupSync();

    uint lobeBit = 1u << original;
    uint lobeCount = countbits(sourceBits);
    uint compact = countbits(sourceBits & (lobeBit - 1));
    uint begin = 32 * compact / lobeCount;
    uint desired = 32 * (compact + 1) / lobeCount - begin;
    if (row == 0 && (sourceBits & lobeBit) != 0)
    {
        uint i = nodeIndex * 90 + 11 * original;
        float3 normal = asfloat(uint3(materialWords[i + 1], materialWords[i + 2], materialWords[i + 3]));
        uint front = 0;
        for (uint d = 0; d < directionCount; ++d)
            if (dot(normal, maskView(d).direction) > 1e-5f) front |= 1u << d;
        frontDirections[original] = front;

        double sum = 0.0L;
        uint start = 8 * node.offset + original * node.count;
        for (uint j = 0; j < node.count; ++j)
        {
            uint p = surfaces[node.offset + j].sortedIndex;
            VisibleSurface surface = surfaces[node.offset + p];
            if ((eligible[p / 32] & (1u << (p % 32))) != 0 &&
                ((surface.lobePair & 15u) == original || (surface.lobePair >> 4) == original))
            {
                double area = 0.0L;
                uint fanCount = polygons[node.offset + p].vertexCount - 2;
                for (uint k = 0; k < fanCount; ++k) area += double(surface.fanAreas[k]);
                // Each uploaded float fan area is nonnegative. Summing four in
                // double cannot overflow if all four are finite.
                if (area > 0.0L && all(isfinite(surface.fanAreas))) sum += area;
            }
            maskCDF[start + j] = sum;
        }
        totalArea[original] = sum;
        if (sum <= 0.0L || front == 0) InterlockedAnd(unfinished, ~lobeBit);
    }
    AllMemoryBarrierWithGroupSync();

    for (uint block = 0; block < attemptsPerSample && unfinished != 0; ++block)
    {
        uint attempt = block * attemptsPerBlock + row;
        uint limit = desired * attemptsPerSample;
        bool active = (unfinished & lobeBit) != 0;
        uint sig = 0;
        if (active && attempt < limit)
            sig = sampleSignature(nodeIndex, original, attempt);
        signatures[lane] = sig;
        GroupMemoryBarrierWithGroupSync();
        if (row == 0 && active)
        {
            uint count = accepted[original];
            for (uint j = 0; j < attemptsPerBlock && attempt + j < limit && count < desired; ++j)
            {
                ++attempted[original];
                uint s = signatures[lane + j];
                if ((s & frontDirections[original]) == 0) continue;
                uint sampleBit = 1u << (begin + count++);
                for (uint d = 0; d < directionCount; ++d)
                    if ((s & (1u << d)) != 0) lobeMasks[original][d] |= sampleBit;
            }
            accepted[original] = count;
            if (count == desired || attempt + attemptsPerBlock >= limit)
                InterlockedAnd(unfinished, ~lobeBit);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane <= directionCount)
    {
        uint bits = 0, valid = 0, attempts = 0, retained = 0;
        for (uint k = 0, c = 0; k < 8; ++k)
        {
            if ((sourceBits & (1u << k)) == 0) continue;
            attempts += attempted[k];
            uint wanted = 32 * (c + 1) / lobeCount - 32 * c / lobeCount;
            if (accepted[k] == wanted)
            {
                valid |= 1u << c;
                retained += wanted;
                if (lane < directionCount) bits |= lobeMasks[k][lane];
            }
            ++c;
        }
        if (lane < directionCount) maskWords[outputBase + lane] = bits;
        else
        {
            maskWords[outputBase + 16] = sourceBits | (valid << 8);
            maskWords[outputBase + 17] = attempts;
            maskWords[outputBase + 18] = retained;
            maskWords[outputBase + 19] = lobeCount;
            maskWords[outputBase + 20] = lobeCount - countbits(valid);
        }
    }
}
