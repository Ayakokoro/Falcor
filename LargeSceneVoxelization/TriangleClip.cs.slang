// One candidate has one result slot. A zero vertex count denotes an empty cell.
// All clipping and area tests use the finest grid's coordinates, including
// during an exact coarse LOD pass. Only the final vertices are scaled.
struct ClipTriangle
{
    float4 vertices[3];
};

struct ClipResult
{
    float4 vertices[6];
    uint vertexCount, padding0, padding1, padding2;
};

StructuredBuffer<ClipTriangle> triangles;
StructuredBuffer<uint4> cells; // triangle index followed by target-level xyz
RWStructuredBuffer<ClipResult> results;

cbuffer params
{
    uint candidateCount, maxDepth, targetLevel;
};

struct WorkingPolygon
{
    float3 vertices[12];
    uint count;
};

float3 intersectPlane(float3 s, float3 e, uint axis, float bound)
{
    precise float3 delta = e - s;
    float denominator = delta[axis];
    if (denominator == 0.0f) return s;
    precise float numerator = bound - s[axis];
    precise float t = numerator / denominator;
    // Refine the GPU division before interpolating. A one-ulp shift can
    // change which side of the next clipping plane a boundary vertex lies on.
    precise float error = mad(-t, denominator, numerator);
    precise float correctedT = mad(error, 1.0f / denominator, t);
    precise float3 point = mad(correctedT, delta, s);
    return point;
}

void clipPlane(WorkingPolygon input, uint axis, float bound, bool lower, out WorkingPolygon output)
{
    output.count = 0;
    if (input.count == 0) return;
    float3 s = input.vertices[input.count - 1];
    bool insideS = lower ? s[axis] >= bound : s[axis] <= bound;
    for (uint i = 0; i < input.count; ++i)
    {
        float3 e = input.vertices[i];
        bool insideE = lower ? e[axis] >= bound : e[axis] <= bound;
        if (insideS != insideE)
            output.vertices[output.count++] = intersectPlane(s, e, axis, bound);
        if (insideE)
            output.vertices[output.count++] = e;
        s = e;
        insideS = insideE;
    }
}

void clipBox(WorkingPolygon triangle, float3 lo, float3 hi, out WorkingPolygon polygon)
{
    polygon = triangle;
    for (uint axis = 0; axis < 3; ++axis)
    {
        WorkingPolygon temp;
        clipPlane(polygon, axis, lo[axis], true, temp);
        clipPlane(temp, axis, hi[axis], false, polygon);
        if (polygon.count == 0) return;
    }
    // Match the baker's comparison with the preceding original vertex,
    // including the wraparound test for the very first vertex.
    if (polygon.count > 3)
    {
        float3 previous = polygon.vertices[polygon.count - 1];
        uint kept = 0;
        for (uint i = 0; i < polygon.count; ++i)
        {
            float3 current = polygon.vertices[i];
            if (any(abs(current - previous) > 1e-6f))
                polygon.vertices[kept++] = current;
            previous = current;
        }
        polygon.count = min(kept, 6u);
    }
}

bool hasArea(WorkingPolygon polygon)
{
    if (polygon.count < 3) return false;
    // Polygon::calcArea sums absolute-coordinate cross products in vertex
    // order. In particular, translating a tiny polygon to the origin here
    // would produce a different occupancy decision on a large grid.
    precise float3 sum = 0.0f;
    for (uint i = 0; i < polygon.count; ++i)
    {
        float3 a = polygon.vertices[i];
        float3 b = polygon.vertices[i + 1 == polygon.count ? 0 : i + 1];
        precise float3 product = a.zxy * b.yzx;
        precise float3 term = mad(a.yzx, b.zxy, -product);
        sum += term;
    }
    precise float square = mad(sum.z, sum.z, mad(sum.x, sum.x, sum.y * sum.y));
    return 0.5f * sqrt(max(0.0f, square)) > 1e-8f;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThread : SV_DispatchThreadID)
{
    uint index = dispatchThread.x;
    if (index >= candidateCount) return;
    uint4 candidate = cells[index];
    ClipTriangle input = triangles[candidate.x];
    WorkingPolygon triangle;
    triangle.count = 3;
    [unroll] for (uint k = 0; k < 3; ++k) triangle.vertices[k] = input.vertices[k].xyz;
    float3 low = min(triangle.vertices[0], min(triangle.vertices[1], triangle.vertices[2]));
    float3 high = max(triangle.vertices[0], max(triangle.vertices[1], triangle.vertices[2]));

    results[index].vertexCount = 0;
    uint scale = 1u << (maxDepth - targetLevel);
    uint3 targetMin = candidate.yzw * scale;
    if (targetLevel != 0 && (any(high < float3(targetMin)) || any(low >= float3(targetMin + scale)))) return;

    WorkingPolygon polygon = triangle;
    // Every clipped ancestor can reject the branch, even when a direct
    // clip against the final cell would pass its numerical area threshold.
    bool testedTriangle = false;
    for (uint level = 0; level <= targetLevel; ++level)
    {
        uint width = 1u << (maxDepth - level);
        uint3 origin = targetMin & ~(width - 1u);
        float3 lo = float3(origin);
        float3 hi = float3(origin + width);
        if (all(low >= lo) && all(high <= hi))
        {
            if (!testedTriangle && !hasArea(triangle)) return;
            testedTriangle = true;
            if (level == targetLevel) polygon = triangle;
        }
        else
        {
            clipBox(triangle, lo, hi, polygon);
            if (!hasArea(polygon)) return;
        }
    }

    float invScale = 1.0f / float(scale);
    for (uint k = 0; k < polygon.count; ++k)
        results[index].vertices[k] = float4(polygon.vertices[k] * invScale, 0.0f);
    results[index].vertexCount = polygon.count;
}
