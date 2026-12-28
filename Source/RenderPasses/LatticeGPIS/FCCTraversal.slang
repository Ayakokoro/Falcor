// Each ray interval lies in one FCC tetrahedron and one trilinear mean
// cell. Both fields restrict to cubics on that interval.
static const uint kRCAbsorbed = 0xffffffffu;

struct FCCPlanes
{
    float4 distance, stride;

    // Orient each coordinate along the ray and start strictly past the
    // entry plane. The fourth lane of a Cartesian grid is always parallel.
    [mutating] void init(float4 position, float4 velocity)
    {
        float4 q = position * sign(velocity);
        distance = (floor(q) + 1.f) - q;
        stride = select(velocity != 0.f, rcp(abs(velocity)), float4(1.e30f));
    }

    float nextT()
    {
        float4 t = distance * stride;
        return min(min(t.x, t.y), min(t.z, t.w));
    }

    [mutating] void advance(float t)
    {
        // Advance every tied plane. Count in grid units to avoid accumulating
        // roundoff from repeatedly adding a nonintegral time step.
        distance += select(distance * stride <= t, float4(1.f), float4(0.f));
    }

#ifdef RC_FCC_SPARSE
    [mutating] void seek(float t)
    {
        // Keep times relative to the object entry even across a long empty
        // gap. Start at the nearest candidate and compare its actual
        // plane time. The extra advance covers rounding on very long rays.
        distance += max(0.f, round(t / stride - distance));
        advance(t);
        advance(t);
    }
#ifdef RC_FCC_ADAPTIVE
    // Snap down to a full plane so the next unskipped Hermite segment
    // still has its original endpoints. Leave the planes untouched here.
    float lastBefore(float t)
    {
        float4 n = floor(t / stride - distance);
        float4 times = (distance + max(n, 0.f)) * stride;
        times = select((n >= 0.f) & (times <= t), times, float4(-1.f));
        return max(max(times.x, times.y), max(times.z, times.w));
    }
#endif
#endif
};

float4 fccDiagonals(float3 p)
{
    return float4(p.x + p.y + p.z, -p.x + p.y + p.z, p.x - p.y + p.z, p.x + p.y - p.z);
}

SdfCell fccMeanCell(int level, int3 i)
{
    SdfCell cell;
    cell.z0 = float4(clipNode(level, i).x, clipNode(level, i + int3(1,0,0)).x,
                     clipNode(level, i + int3(0,1,0)).x, clipNode(level, i + int3(1,1,0)).x);
    cell.z1 = float4(clipNode(level, i + int3(0,0,1)).x, clipNode(level, i + int3(1,0,1)).x,
                     clipNode(level, i + int3(0,1,1)).x, clipNode(level, i + 1).x);
    return cell;
}

#if defined(RC_FCC_MULTILEVEL) && !defined(RC_FCC_CACHED)
// Re-express c(a + r*u) in the fine piece's coordinates u. This is the
// exact Taylor expansion of a total-degree cubic. The first four terms
// come from its value and gradient, the next six from its Hessian, and
// translation leaves the homogeneous cubic terms unchanged.
void fccAddCoarse(inout FCCPiece fine, FCCPiece c, float3 a, float r)
{
    float4 jet = c.eval(a);
    fine.p[0]  += jet.x;
    fine.p[10] += r * jet.y;
    fine.p[4]  += r * jet.z;
    fine.p[1]  += r * jet.w;

    float r2 = r * r;
    fine.p[16] += r2 * (c.p[16] + 3*a.x*c.p[19] +   a.y*c.p[18] +   a.z*c.p[17]); // xx
    fine.p[13] += r2 * (c.p[13] + 2*a.x*c.p[18] + 2*a.y*c.p[15] +   a.z*c.p[14]); // xy
    fine.p[11] += r2 * (c.p[11] + 2*a.x*c.p[17] +   a.y*c.p[14] + 2*a.z*c.p[12]); // xz
    fine.p[7]  += r2 * (c.p[7]  +   a.x*c.p[15] + 3*a.y*c.p[9]  +   a.z*c.p[8]);  // yy
    fine.p[5]  += r2 * (c.p[5]  +   a.x*c.p[14] + 2*a.y*c.p[8]  + 2*a.z*c.p[6]);  // yz
    fine.p[2]  += r2 * (c.p[2]  +   a.x*c.p[12] +   a.y*c.p[6]  + 3*a.z*c.p[3]);  // zz

    float r3 = r2 * r;
    fine.p[3]  += r3 * c.p[3];
    fine.p[6]  += r3 * c.p[6];
    fine.p[8]  += r3 * c.p[8];
    fine.p[9]  += r3 * c.p[9];
    fine.p[12] += r3 * c.p[12];
    fine.p[14] += r3 * c.p[14];
    fine.p[15] += r3 * c.p[15];
    fine.p[17] += r3 * c.p[17];
    fine.p[18] += r3 * c.p[18];
    fine.p[19] += r3 * c.p[19];
}

// Level m starts (2^m-1) fine steps along x. Its axial planes lie on
// integer fine coordinates, and every diagonal lies on an odd fine sum.
// Thus one fine tetrahedron selects one polynomial from every scale.
FCCPiece fccDirectSum(float3 center, uint id, uint fieldSeed, inout FCCStencil stencil,
                      out float3 anchor, out float scale)
{
    FCCPiece piece = fccPieceAtLevel(center, id, fieldSeed, 0u, stencil, anchor, scale);
    [loop] for (uint level = 1u; level < gFccLevels[id]; ++level)
    {
        float3 coarseAnchor;
        float coarseScale;
        FCCStencil scratch = {};
        FCCPiece c = fccPieceAtLevel(center, id, fieldSeed, level, scratch, coarseAnchor, coarseScale);
        // Compute (anchor - coarseAnchor)*coarseScale from integer sites.
        // The shift (2^level-1)*e_x then cancels exactly even far from zero.
        float inv = exp2(-float(level));
        int3 ex = int3(1, 0, 0);
        float3 a = (float3(stencil.base + ex) * inv - float3(scratch.base + ex)) * float(scratch.orient);
        float r = float(scratch.orient * stencil.orient) * inv;
        fccAddCoarse(piece, c, a, r);
    }
    return piece;
}
#endif

// Contiguous active ranges share the field value and the sign immediately
// to the left of a zero, including a zero exactly on a change of level.
struct FCCBoundary
{
    float previous;
    bool positiveOnLeft;
    bool connected;
};

bool fccTraceRange(float3 local, float3 d, float start, float lo, float lengthT, uint id, uint level, float meanSlope,
                   bool shadow, uint fieldSeed, inout FCCBoundary boundary, inout RCHit hit)
{
    float4 object = gField.clipLevels[id];
#ifdef RC_FCC_SPARSE
    float pitch = fccPitch(id) * exp2(float(level));
    float3 noiseLocal = local - fccOrigin(id, pitch);
#else
    float pitch = fccPitch(id);
    float3 noiseLocal = local;
#endif
    float3 meanOrigin = local / object.w, meanDir = d / object.w;
    FCCPlanes axes, diagonals, faces;
    axes.init(float4(noiseLocal / pitch, 0.f), float4(d / pitch, 0.f));
    // The four signed coordinate sums cross odd multiples of the FCC pitch.
    diagonals.init((fccDiagonals(noiseLocal) / pitch - 1.f) * .5f, fccDiagonals(d) / (2.f * pitch));
    faces.init(float4(meanOrigin, 0.f), float4(meanDir, 0.f));
#ifdef RC_FCC_SPARSE
    if (lo > 0.f)
    {
        axes.seek(lo);
        diagonals.seek(lo);
        faces.seek(lo);
    }
#endif

    FCCStencil stencil = {};
    [loop] while (lo < lengthT)
    {
        float end = min(lengthT, min(axes.nextT(), diagonals.nextT()));
        // Coincident boundaries can round onto the current parameter.
        // Consume those planes without discarding the rest of the range.
        if (end <= lo) { axes.advance(lo); diagonals.advance(lo); continue; }
        float3 anchor;
        float scale;
        // Keep the entire stencil in object-local coordinates. A round trip
        // through world space can move the midpoint outside the cache halo.
        float3 center = clamp(local + d * (.5f * (lo + end)), 0.f, gField.validCells[id] * object.w);
#ifdef RC_FCC_SPARSE
        FCCPiece piece = fccPieceAtLevel(center, id, fieldSeed, level, stencil, anchor, scale);
#elif defined(RC_FCC_MULTILEVEL) && !defined(RC_FCC_CACHED)
        FCCPiece piece = fccDirectSum(center, id, fieldSeed, stencil, anchor, scale);
#else
        FCCPiece piece = fccPieceAt(center, id, fieldSeed, stencil, anchor, scale);
#endif
        float3 noiseOrigin = (local - anchor) * scale, noiseDir = d * scale;
        float4 a = piece.eval(noiseOrigin + lo * noiseDir);
#ifdef RC_FCC_ADAPTIVE
        // On a single tetrahedron the noise is cubic along the ray.
        // Its derivative is a quadratic Bezier curve with these three
        // controls. Bound it over the *whole* piece once, not per voxel.
        float span = end - lo;
        float4 z = piece.eval(noiseOrigin + end * noiseDir);
        float ga = dot(a.yzw, noiseDir), gz = dot(z.yzw, noiseDir);
        float gm = 3.f * (z.x - a.x) / span - ga - gz;
        float noiseSlope = max(abs(gm), max(abs(ga), abs(gz)));
        float invSlope = .999f / max(1.e-20f, meanSlope + noiseSlope);
        // Reserve distance for FP32 plane times and local coordinate
        // reconstruction, especially for tiny intervals far from entry.
        float rounding = 1.e-6f * (lo + end + max(max(abs(local.x), abs(local.y)), abs(local.z)));
#endif
        [loop] while (lo < end)
        {
            float cellStart = lo;
            float hi = min(end, faces.nextT());
            if (hi <= lo) { faces.advance(lo); continue; }
#ifdef RC_FCC_ADAPTIVE
            // If the current sign is certified through several cells,
            // visit only the final endpoint. Select its original one-sided
            // mean cell to preserve the shared value at the next segment.
            bool bypass = false;
            if (boundary.connected)
            {
                float value = abs(boundary.previous);
                float margin = 2.e-5f * (value + abs(a.x) + abs(z.x)) + 1.e-6f * object.w;
                float safe = (value - margin) * invSlope - rounding;
                if (safe > hi - lo)
                {
                    bypass = true;
                    float jump = safe > end - lo ? end : faces.lastBefore(lo + safe);
                    if (jump > hi && jump - lo < safe)
                    {
                        float4 grid = faces.distance + max(0.f, round(jump / faces.stride - faces.distance));
                        grid -= select(grid * faces.stride >= jump, float4(1.f), float4(0.f));
                        float4 times = grid * faces.stride;
                        cellStart = max(lo, max(max(times.x, times.y), times.z));
                        hi = jump;
                    }
                }
            }
#endif
            // A midpoint selects the one-sided mean polynomial even for a
            // negative ray starting exactly on a voxel face.
            float3 mid = meanOrigin + (.5f * (cellStart + hi)) * meanDir;
            int3 i = clamp(int3(floor(mid)), int3(0), gField.objectCells[id].xyz - 1);
            SdfCell mean = fccMeanCell(int(id), i);
            float3 v = meanOrigin - float3(i);
            float3 v0 = saturate(v + lo * meanDir), v1 = saturate(v + hi * meanDir);

            // Carry the common value through cuts to avoid a numerical gap
            // at zero. Recompute the mean slope from this side of the face.
            float left = boundary.connected ? boundary.previous : mean.value(v0) + a.x;
            if (start == 0.f && lo == 0.f && left < 0.f)
            {
                hit.id = kRCAbsorbed;
                return true;
            }
            float4 b = piece.eval(noiseOrigin + hi * noiseDir);
            float right = mean.value(v1) + b.x;
#ifdef RC_FCC_ADAPTIVE
            if (bypass)
            {
                // A sign disagreement (or a boundary zero) indicates a
                // numerically ambiguous bound. Retry the original interval
                // with all jumps disabled for the rest of the tetrahedron.
                if (!(left < 0.f ? right < 0.f : right > 0.f))
                {
                    invSlope = 0.f;
                    continue;
                }
                boundary.previous = right;
                boundary.positiveOnLeft = left > 0.f;
                a = b;
                if (hi > faces.nextT()) faces.seek(hi);
                else faces.advance(hi);
                lo = hi;
                continue;
            }
#endif
            float dl = dot(a.yzw, noiseDir) + dot(mean.gradient(v0), meanDir);
            float dr = dot(b.yzw, noiseDir) + dot(mean.gradient(v1), meanDir);
            float width = hi - lo;
            float4 poly = latticeHermite(float2(left, dl * width), float2(right, dr * width));
            float u;
            if (latticeFirstDowncrossing(poly, right, boundary.positiveOnLeft, u, shadow))
            {
                if (shadow) return true;
                float root = lo + width * u;
                hit.id = id;
                hit.t = start + root;
                hit.gradient = mean.gradient(saturate(v + root * meanDir)) / object.w
                             + piece.eval(noiseOrigin + root * noiseDir).yzw * scale;
                return true;
            }
            boundary.previous = right;
            boundary.connected = true;
            a = b;
            lo = hi;
            faces.advance(hi);
        }
        axes.advance(end);
        diagonals.advance(end);
    }
    return false;
}

bool fccTraceObject(float3 local, float3 d, float start, float stop, uint id,
                    bool shadow, uint fieldSeed, inout RCHit hit)
{
    FCCBoundary boundary = {};
    float lengthT = stop - start;
#ifndef RC_FCC_SPARSE
    return fccTraceRange(local, d, start, 0.f, lengthT, id, 0u, 0.f, shadow, fieldSeed, boundary, hit);
#else
    uint3 dims = gFccTileDims[id].xyz;
    float width = fccTileWidth(id);
    float3 q = local / width;
    // Use the cell in front of the entry point at an exact face. Parallel
    // rays on the upper slab use the last tile and never step along that axis.
    int3 step = int3(sign(d));
    int3 tile = clamp(int3(select(d < 0.f, ceil(q) - 1.f, floor(q))), int3(0), int3(dims) - 1);
    float3 edge = select(d < 0.f, q - float3(tile), float3(tile + 1) - q);
    float3 stride = select(d != 0.f, width / abs(d), float3(0.f));
    float lo = 0.f;
    int tag = fccTileLevel(id, tile);
    [loop] while (lo < lengthT)
    {
#ifdef RC_FCC_HIERARCHY
        // All 64 children carry the same certificate. Use the child at
        // the outgoing corner as a representative while stepping whole
        // macrocells, and switch back to individual children only once
        // at the end of the empty run. Plane times stay in fine units.
        if (tag <= -3)
        {
            int3 remaining = select(step < 0, tile, ~tile) & 3;
            int3 corner = tile + step * remaining;
            float3 farEdge = edge + float3(remaining);
            float baseT = lo;
            [loop] for (;;)
            {
                bool3 live = (step != 0) & (uint3(corner + step) < dims);
                float3 t = select(live, farEdge * stride, float3(lengthT));
                float exitT = min(lengthT, min(t.x, min(t.y, t.z)));
                if (tag == -4 && start == 0.f && lo == 0.f && exitT > 0.f)
                {
                    hit.id = kRCAbsorbed;
                    return true;
                }
                if (exitT >= lengthT) return false;
                int3 jump = select(t <= exitT, int3(4), int3(0));
                corner += jump * step;
                farEdge += float3(jump);
                lo = exitT;
                tag = fccTileLevel(id, corner);
                if (tag >= -2) break;
            }
            if (lo > baseT)
            {
                boundary.connected = false;
                boundary.positiveOnLeft = false;
            }
            // Estimate the nearest fine plane, then test its actual time
            // with the same multiply and <= tie rule as the flat DDA.
            // Clamp to the newly entered macrocell on each axis, including
            // the stationary coordinates of an axis-aligned shadow ray.
            float3 last = float3(abs(corner - tile));
            float3 crossed = clamp(round(lo * (abs(d) / width) - edge), max(0.f, last - 3.f), last);
            crossed = min(last, crossed + select((edge + crossed) * stride <= lo, float3(1.f), float3(0.f)));
            tile += int3(crossed) * step;
            edge += crossed;
            tag = fccTileLevel(id, tile);
        }
#endif
        // One shared coefficient lattice per level. Do not split a cubic
        // at a tile face if the next tile uses the very same lattice.
        float hi;
        int level = tag < 0 ? tag : tag & 255;
        float meanSlope = 0.f;
        [loop] for (;;)
        {
#ifdef RC_FCC_ADAPTIVE
            if (tag >= 0) meanSlope = max(meanSlope, asfloat(uint(tag) & 0xffffff00u));
#endif
            bool3 live = (step != 0) & (uint3(tile + step) < dims);
            float3 t = select(live, edge * stride, float3(lengthT));
            hi = min(lengthT, min(t.x, min(t.y, t.z)));
            if (hi >= lengthT) break;
            int3 axes = select(t <= hi, int3(1), int3(0));
            tile += axes * step;
            edge += float3(axes);
            tag = fccTileLevel(id, tile);
            if ((tag < 0 ? tag : tag & 255) != level) break;
        }
        if (hi > lo)
        {
            if (level < 0)
            {
                // A path born inside a culled solid must not escape.
                if (level == -2 && start == 0.f && lo == 0.f)
                {
                    hit.id = kRCAbsorbed;
                    return true;
                }
                boundary.connected = false;
                boundary.positiveOnLeft = false;
            }
            else if (fccTraceRange(local, d, start, lo, hi, id, uint(level), meanSlope, shadow, fieldSeed, boundary, hit))
                return true;
            lo = hi;
        }
    }
    return false;
#endif
}

// The wavefront scheduler must use exactly the same closed box and
// half-open ray interval as traversal, including parallel rays on a face.
bool fccIntersectBox(float3 offset, float3 size, bool3 parallel, float3 invDir, float limit,
                     out float start, out float stop)
{
    float3 low = -offset * invDir, high = (size - offset) * invDir;
    float3 nearT = select(parallel, float3(-1.e30f), min(low, high));
    float3 farT = select(parallel, float3(1.e30f), max(low, high));
    start = max(0.f, max(nearT.x, max(nearT.y, nearT.z)));
    stop = min(limit, min(farT.x, min(farT.y, farT.z)));
    return start < stop && !any(parallel & ((offset < 0.f) | (offset > size)));
}

bool rcTrace(float3 o, float3 d, float limit, bool shadow, uint fieldSeed, out RCHit hit)
{
    hit = {};
    hit.t = limit;
    bool found = false;
    bool3 parallel = d == 0.f;
    float3 invDir = select(parallel, float3(0.f), rcp(d));
    [loop] for (uint id = 0; id < RC_OBJECTS; ++id)
    {
        float4 object = gField.clipLevels[id];
        float3 offset = o - object.xyz;
        float3 size = gField.validCells[id] * object.w;
        float start, stop;
        if (!fccIntersectBox(offset, size, parallel, invDir, hit.t, start, stop)) continue;
        if (fccTraceObject(offset + start * d, d, start, stop, id, shadow, fieldSeed, hit))
        {
            if (shadow || hit.id == kRCAbsorbed) return true;
            found = true;
        }
    }
    return found;
}
