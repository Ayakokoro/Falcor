// Draw whole clipmap cells intersecting the selected band, using the same
// finest-level selection and transition nodes as unified GPIS intersections.
bool showVoxelInBand(UnifiedFieldCell cell, float k)
{
    float lower = 3.402823466e38f, upper = -3.402823466e38f;
    [unroll] for (int i = 0; i < 8; ++i)
    {
        float mu = cell.nodes[i].x;
        float width = k * cell.nodes[i].y + 1.e-5f * abs(mu);
        lower = min(lower, mu - width);
        upper = max(upper, mu + width);
    }
    return lower <= 0.f && upper >= 0.f;
}

float2 voxelFaceUV(float3 p, int axis)
{
    return axis == 0 ? p.yz : (axis == 1 ? p.xz : p.xy);
}

float3 shadeClipmapVoxel(ClipRayGrid grid, UnifiedFieldCell cell, float t, float cellEnd,
                         float rayStart, float3 direction, float rayLength)
{
    // Compute the actual slab normals. At an edge or corner the axis order
    // provides a deterministic tie break; parallel axes never supply a face.
    float entry = -3.4e38f, exitT = 3.4e38f;
    int entryAxis = 0, exitAxis = 0;
    [unroll] for (int k = 0; k < 3; ++k)
    {
        if (grid.step[k] == 0) continue;
        float lower = float(grid.cell[k]) - grid.p[k];
        float a = (lower + (grid.step[k] < 0 ? 1.f : 0.f)) * grid.invD[k];
        float b = (lower + (grid.step[k] > 0 ? 1.f : 0.f)) * grid.invD[k];
        if (a > entry) { entry = a; entryAxis = k; }
        if (b < exitT) { exitT = b; exitAxis = k; }
    }
    bool inside = rayStart == 0.f && t == 0.f && entry < 0.f;
    float hit = inside ? cellEnd : t;
    int axis = inside ? exitAxis : entryAxis;
    float3 normal = 0.f;
    normal[axis] = inside ? grid.step[axis] : -grid.step[axis];
    float3 f = saturate(grid.p - float3(grid.cell) + (hit - grid.begin) * grid.indexDir);
    float2 uv = voxelFaceUV(f, axis);
    float2 edgeDistance = min(uv, 1.f - uv);

    // Project a pixel onto the hit plane so grid lines retain roughly the
    // same screen width as a cell recedes. Fade under-resolved lines smoothly.
    float3 dx = (2.f / CB.gFrameDim.x) * CB.gCameraU;
    float3 dy = (2.f / CB.gFrameDim.y) * CB.gCameraV;
    float3 footprint = (abs(dx - direction * (dx[axis] / direction[axis])) +
                        abs(dy - direction * (dy[axis] / direction[axis]))) *
                       ((rayStart + hit) / (rayLength * grid.voxelWidth));
    float2 pixelWidth = voxelFaceUV(footprint, axis);
    float2 halfLine = clamp(0.6f * pixelWidth, 0.018f, 0.085f);
    float2 feather = clamp(0.5f * pixelWidth, 0.002f, 0.06f);
    float2 fill = smoothstep(halfLine - feather, halfLine + feather, edgeDistance);
    fill = lerp(fill, 1.f - 2.f * halfLine, smoothstep(0.35f, 1.f, pixelWidth));

    float cloudWeight = GPIS_FIXED_CLOUD_PAIR ? 1.f :
        (GPIS_SIGNED_PHASE ? 0.f : saturate(cell.evaluate(float3(0.5f)).value.w));
    float3 albedo = lerp(float3(0.66f, 0.30f, 0.10f), float3(0.32f, 0.73f, 0.96f), cloudWeight);
    float faceLight = 0.58f + 0.47f * dot(normal, normalize(float3(-0.48f, 0.86f, 0.38f)));
    float levelLight = (grid.level & 1) == 0 ? 1.f : 0.85f;
    return albedo * (faceLight * levelLight * lerp(0.22f, 1.f, fill.x * fill.y));
}

float3 clipmapVoxelView(float3 origin, float3 direction, float rayLength)
{
    float3 background = lerp(float3(0.028f, 0.038f, 0.052f), float3(0.085f, 0.12f, 0.16f),
                             saturate(0.5f + 0.5f * direction.y));
    float2 span = float2(0.f, 1.e30f);
    if (!clipBox(origin, direction, gField.boundsMin, gField.boundsMax, span)) return background;
    origin += span.x * direction;
    float limit = span.y - span.x;
    ClipRayGrid grid = beginClipRayGrid(origin, direction, 0.f, limit);
    float t = 0.f;
    float width = CB.gFieldBandSigma > 0.f ? CB.gFieldBandSigma : 2.f;
    bool useOctree = CB.gFieldBandSigma > 0.f && gField.octreeNodeCount != 0u;
    float unknownEnd = 0.f;
    [loop] while (t < limit)
    {
        if (useOctree && t >= unknownEnd)
        {
            float nodeEnd;
            float side = unifiedOctreeRegion(grid, nodeEnd);
            if (side != 0.f && nodeEnd > t)
            {
                t = nodeEnd;
                if (t >= limit) break;
                if (t >= grid.end) grid = beginClipRayGrid(origin, direction, t, limit);
                else grid.cell = unifiedCellAfterJump(grid, t);
                continue;
            }
            unknownEnd = nodeEnd;
        }
        float3 edges = grid.nextFaces();
        float cellEnd = min(grid.end, min(edges.x, min(edges.y, edges.z)));
        if (cellEnd > t)
        {
            UnifiedFieldCell cell = loadUnifiedCell(grid);
            if (showVoxelInBand(cell, width))
                return shadeClipmapVoxel(grid, cell, t, cellEnd, span.x, direction, rayLength);
            t = cellEnd;
        }
        if (t >= limit) break;
        if (t >= grid.end) grid = beginClipRayGrid(origin, direction, t, limit);
        else
        {
            [unroll] for (int k = 0; k < 3; ++k)
                if (edges[k] <= t) grid.cell[k] += grid.step[k];
        }
    }
    return background;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= CB.gFrameDim)) return;
    writeEmptyGuides(id.xy);
    float2 ndc = ((float2(id.xy) + 0.5f) / float2(CB.gFrameDim)) * 2.f - 1.f;
    float3 ray = CB.gCameraW + ndc.x * CB.gCameraU - ndc.y * CB.gCameraV;
    float rayLength = length(ray);
    float3 color = clipmapVoxelView(CB.gCameraPosition, ray / rayLength, rayLength);
    gOutput[id.xy] = float4(color, 1.f);
}
