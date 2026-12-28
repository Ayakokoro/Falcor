import Utils.Color.ColorHelpers;
import Utils.Math.MathHelpers;
#ifdef RC_ENV
import Scene.Lights.EnvMap;
ParameterBlock<EnvMap> gSceneEnvMap;
#endif
#include "ReCacheCommon.slang"
#include "GPISBSDF.slang"

struct ReCacheParams
{
#if defined(RC_MARCH3D) || defined(RC_FCC)
    uint realizationSeed, marchShared;
    float marchStepInEll;
#else
    uint4 dims[2];
    float2 widths;
    uint skipEmpty;
#endif
    uint2 frameDim;
    float3 cameraPosition, cameraU, cameraV, cameraW;
    uint frameSeed, maxScatters, primary, distance, normals;
    float3 sun, irradiance;
    float sky;
    float3 ground;
    float extent;
    uint useMIS;
#ifdef RC_QUAD
    float4 quad; // centre.xyz and side length, with outward normal -Y
    float3 quadLe;
#endif
};
uniform ReCacheParams CB;
#if !defined(RC_MARCH3D) && !defined(RC_FCC)
StructuredBuffer<RCTile> gTiles;
StructuredBuffer<int> gTileMap;
StructuredBuffer<uint> gActiveTiles, gActiveVoxels;
StructuredBuffer<float4> gCorners;
#ifdef RC_VOXEL_SLOPE
StructuredBuffer<uint2> gIntervals;
#endif
#endif
RWTexture2D<float4> gOutput;

struct RCHit
{
    float t;
    uint id;
    float3 gradient;
};

// The object clipping planes are independent of the padded volume of the last tile.
float rcMean(float3 uv, uint id)
{
#if RC_OBJECTS > 1
    if (id != 0) return gField.mean1.SampleLevel(gLinear, uv, 0);
#endif
    return gField.mean0.SampleLevel(gLinear, uv, 0);
}

float3 rcMeanGradient(float3 uv, float3 texel, float h, uint id)
{
#ifdef RC_CELL_GRADIENT
    // Derivative of the actual trilinear mean on the selected cell. A
    // centred stencil can straddle both sides of a thin sheet.
    float3 p = uv / texel - .5f;
    int3 i = clamp(int3(floor(p)), int3(0), gField.objectCells[id].xyz - 1);
    SdfCell cell;
    cell.z0 = float4(clipNode(id, i).x, clipNode(id, i + int3(1,0,0)).x,
                     clipNode(id, i + int3(0,1,0)).x, clipNode(id, i + int3(1,1,0)).x);
    cell.z1 = float4(clipNode(id, i + int3(0,0,1)).x, clipNode(id, i + int3(1,0,1)).x,
                     clipNode(id, i + int3(0,1,1)).x, clipNode(id, i + 1).x);
    return cell.gradient(saturate(p - float3(i))) / h;
#else
    float3 x = float3(texel.x, 0, 0);
    float3 y = float3(0, texel.y, 0);
    float3 z = float3(0, 0, texel.z);
    return float3(rcMean(uv+x,id) - rcMean(uv-x,id), rcMean(uv+y,id) - rcMean(uv-y,id),
                  rcMean(uv+z,id) - rcMean(uv-z,id)) * (.5f/h);
#endif
}

#ifdef RC_MEAN_FACES
// Optional diagnostic for narrow troughs in the trilinear mean. Split a
// proposed step at each mean-grid plane, independently of the noise grid.
// This still cannot guarantee crossings strictly inside a mean cell.
struct RCMeanFaces
{
    float3 edge, stride;

    [mutating] void init(float3 entry, float3 d, float4 object)
    {
        float3 u = (entry - object.xyz) / object.w;
        float3 dist = select(d > 0.f, floor(u) + 1.f - u, u - ceil(u) + 1.f);
        stride = select(d != 0.f, object.w / abs(d), float3(1.e30f));
        edge = dist * stride;
    }

    [mutating] float clipStep(float t, float proposed)
    {
        edge += select(edge <= t, stride, float3(0.f));
        return min(proposed, min(edge.x, min(edge.y, edge.z)));
    }
};
#endif

#if defined(RC_FCC)
#include "CubicCrossing.slang"
#include "FCCNoise.slang"
#include "FCCTraversal.slang"
#elif defined(RC_MARCH3D)
#include "March3D.slang"
#else
float rcMax4(float4 v) { return max(max(v.x,v.y),max(v.z,v.w)); }

struct RCNoise
{
    float4 a, b, c, d, e, f, g, h;

    SdfCell values()
    {
        SdfCell cell;
        cell.z0 = float4(a.x,b.x,c.x,d.x);
        cell.z1 = float4(e.x,f.x,g.x,h.x);
        return cell;
    }
    float3 shadingGradient(float3 p)
    {
        float4 xy = lerp(lerp(a,b,p.x),lerp(c,d,p.x),p.y);
        float4 zw = lerp(lerp(e,f,p.x),lerp(g,h,p.x),p.y);
        return lerp(xy,zw,p.z).yzw;
    }
};

RCNoise rcLoad(uint i, uint m)
{
    RCNoise q;
    uint j = i + m*m;
    q.a = gCorners[i];     q.b = gCorners[i+1];
    q.c = gCorners[i+m];   q.d = gCorners[i+m+1];
    q.e = gCorners[j];     q.f = gCorners[j+1];
    q.g = gCorners[j+m];   q.h = gCorners[j+m+1];
    return q;
}

// Each partial of a trilinear interpolant is bilinear. Bound its magnitude by
// the largest of the four edge differences parallel to the corresponding axis.
float rcNoiseSlope(SdfCell cell)
{
    float4 a = cell.z0, b = cell.z1;
    float x = rcMax4(abs(float4(a.yw - a.xz, b.yw - b.xz)));
    float y = rcMax4(abs(float4(a.zw - a.xy, b.zw - b.xy)));
    float z = rcMax4(abs(b - a));
    return sqrt(x*x + y*y + z*z);
}

// Work in local distances from the voxel entry to preserve small increments.
bool rcCross(RCTile tile, uint id, uint3 voxel, float invWidth, float3 o, float3 d,
             float start, float stop, bool shadow, inout RCHit hit)
{
    uint m = tile.n + 1;
    uint corner = tile.cornerBase + rcIndex(voxel, m);
    SdfCell cell = rcLoad(corner, m).values();
    float4 object = gField.clipLevels[id];
    float3 texel = rcp(float3(gField.objectCells[id].xyz + 1));
    float3 entry = o + d*start;
    float3 p = (entry-tile.origin)*invWidth - float3(voxel);
    float3 dp = d*invWidth;
    float3 uv = ((entry-object.xyz)/object.w + .5f)*texel;
    float3 duv = d * (texel/object.w);
#ifdef RC_VOXEL_SLOPE
    float meanSlope = asfloat(gIntervals[tile.voxelBase + rcIndex(voxel,tile.n)].y);
#else
    float meanSlope = tile.gradBound;
#endif
    float invL = rcp(max(meanSlope + rcNoiseSlope(cell)*invWidth, 1.e-20f));
    float prev = rcMean(uv, id) + cell.value(saturate(p));
    float t = 0.f;
    float dt = stop-start;
#ifdef RC_MEAN_FACES
    RCMeanFaces faces;
    faces.init(entry, d, object);
#endif
    [loop] while (t < dt)
    {
        float next = min(dt, t + max(abs(prev)*invL, object.w));
#ifdef RC_MEAN_FACES
        next = faces.clipStep(t, next);
#endif
        if (next <= t) break;
        float cur = rcMean(uv + duv*next, id) + cell.value(saturate(p + dp*next));
        if (prev > 0.f && cur <= 0.f)
        {
            if (shadow) return true;
            // Evaluate the next two bisections in parallel. At most three
            // nearby texture lookups are in flight per round instead of one.
            [loop] for (int k = 0; k < 4; ++k)
            {
                float mid = .5f*(t+next);
                float left = .5f*(t+mid), right = .5f*(mid+next);
                float v = rcMean(uv + duv*mid, id) + cell.value(saturate(p + dp*mid));
                float vl = rcMean(uv + duv*left, id) + cell.value(saturate(p + dp*left));
                float vr = rcMean(uv + duv*right, id) + cell.value(saturate(p + dp*right));
                t = v > 0.f ? (vr > 0.f ? right : mid) : (vl > 0.f ? left : t);
                next = v > 0.f ? (vr > 0.f ? next : right) : (vl > 0.f ? mid : left);
            }
            float root = .5f*(t+next);
            hit.t = start+root;
            hit.id = id;
            hit.gradient = rcMeanGradient(uv + duv*root, texel, object.w, id)
                         + rcLoad(corner, m).shadingGradient(saturate(p+dp*root));
            return true;
        }
        t = next;
        prev = cur;
    }
    return false;
}

// Masks advance every tied axis at edges and corners. Parallel axes have
// infinite crossing times and never enter a cell on the opposite side.
struct RCDDA
{
    int3 cell;
    float3 edge;
    float3 stepT;
    float nextT() { return min(edge.x, min(edge.y,edge.z)); }
    [mutating] void advance(int3 direction, float at)
    {
        bool3 axes = edge <= at;
        cell += select(axes, direction, int3(0));
        edge += select(axes, stepT, float3(0.f));
    }
};

RCDDA rcBegin(float3 local, int3 dims, float width, float3 invDir, int3 direction, float t)
{
    RCDDA s;
    s.cell = clamp(int3(floor(local)), int3(0), dims-1);
    s.stepT = abs(width*invDir);
    float3 boundary = float3(s.cell) + select(direction > 0, float3(1.f), float3(0.f));
    s.edge = select(direction != 0, t + (boundary-local) * (width*invDir), float3(1.e30f));
    return s;
}

bool rcTile(uint index, uint id, float3 o, float3 d, float3 invDir, int3 direction, float start, float stop,
            bool shadow, inout RCHit hit)
{
    RCTile tile = gTiles[index];
    float width = CB.widths[id]/float(tile.n);
    float invWidth = rcp(width);
    RCDDA dda = rcBegin((o+d*start-tile.origin)*invWidth, int3(tile.n), width, invDir, direction, start);
    float t = start;
    [loop] while (all(uint3(dda.cell) < tile.n))
    {
        float end = min(stop, dda.nextT());
        uint3 coord = uint3(dda.cell);
        if (t < end && (CB.skipEmpty == 0 || gActiveVoxels[tile.voxelBase + rcIndex(coord,tile.n)] != 0))
        {
            if (rcCross(tile, id, coord, invWidth, o, d, t, end, shadow, hit)) return true;
        }
        if (end >= stop) break;
        dda.advance(direction,end);
        t = max(t,end);
    }
    return false;
}

bool rcTrace(float3 o, float3 d, float limit, bool shadow, uint fieldSeed, out RCHit hit)
{
    hit = {};
    hit.t = limit;
    int3 direction = int3(sign(d));
    float3 invDir = select(direction != 0, rcp(d), float3(1.e30f));
    bool found = false;
    [loop] for (uint id = 0; id < RC_OBJECTS; ++id)
    {
        float4 object = gField.clipLevels[id];
        float3 offset = o-object.xyz;
        float3 low = -offset*invDir;
        float3 high = (gField.validCells[id]*object.w - offset)*invDir;
        float3 nearT = min(low,high), farT = max(low,high);
        float t = max(max(nearT.x,nearT.y),max(0.f,nearT.z));
        float stop = min(min(farT.x,farT.y),min(hit.t,farT.z));
        if (t >= stop) continue;
        uint4 dim = CB.dims[id];
        float width = CB.widths[id];
        RCDDA dda = rcBegin((offset + d*t)/width, int3(dim.xyz), width, invDir, direction, t);
        [loop] while (all(uint3(dda.cell) < dim.xyz))
        {
            uint3 c = uint3(dda.cell);
            int index = gTileMap[dim.w + c.x + dim.x*(c.y + dim.y*c.z)];
            float end = min(stop, dda.nextT());
            if (t < end && index >= 0 && (CB.skipEmpty == 0 || gActiveTiles[max(0,index)] != 0))
            {
                if (rcTile(index,id,o,d,invDir,direction,t,end,shadow,hit))
                {
                    if (shadow) return true;
                    found = true;
                    break;
                }
            }
            if (end >= stop) break;
            dda.advance(direction,end);
            t = max(t,end);
        }
    }
    return found;
}

#endif

float3 rcSky(float3 d)
{
#ifdef RC_ENV
    return CB.sky * gSceneEnvMap.eval(d);
#else
    return CB.sky * lerp(float3(.09f,.08f,.07f),float3(.55f,.68f,.86f),.5f+.5f*d.y);
#endif
}

float rcGround(float3 p, float3 d)
{
    if (CB.extent > 0.f && d.y < 0.f && p.y > gField.groundY)
    {
        float t = (gField.groundY - p.y) / d.y;
        if (all(abs(p.xz + d.xz*t) <= CB.extent)) return t;
    }
    return 1.e30f;
}

float rcDraw(uint bits) { return (float(latticeHash(bits) >> 9) + .5f) / 8388608.f; }

#ifdef RC_ENV_IMPORTANCE
// Falcor's EnvMapSampler creates an equal-area luminance pyramid. The GPIS
// pass binds only the environment, so no global triangle scene is needed.
struct RCImportance
{
    SamplerState importanceSampler;
    Texture2D<float> importanceMap;
    float2 importanceInvDim;
    uint importanceBaseMip;
};
uniform RCImportance gImportance;

float rcEnvPdf(float3 d)
{
    float2 uv = ndir_to_oct_equal_area_unorm(gSceneEnvMap.toLocal(d));
    float w = gImportance.importanceMap.SampleLevel(gImportance.importanceSampler, uv, 0);
    float mean = gImportance.importanceMap.Load(int3(0,0,gImportance.importanceBaseMip));
    return max(w,0.f) * .07957747155f / max(mean,1.e-30f);
}

// Choose one half, retaining the residual uniform for the finer levels.
uint rcSplit(inout float u, float a, float b)
{
    float p = a / max(a+b,1.e-30f);
    bool right = u >= p;
    u = min(.99999994f, (right ? u-p : u) / max(1.e-30f, right ? 1.f-p : p));
    return uint(right);
}

float3 rcEnvDirection(uint key)
{
    float u = rcDraw(key), v = rcDraw(key ^ 0x27d4eb2fu);
    uint2 cell = 0;
    [loop] for (int level = int(gImportance.importanceBaseMip)-1; level >= 0; --level)
    {
        cell *= 2;
        float a = gImportance.importanceMap.Load(int3(cell,level));
        float b = gImportance.importanceMap.Load(int3(cell+uint2(1,0),level));
        float c = gImportance.importanceMap.Load(int3(cell+uint2(0,1),level));
        float e = gImportance.importanceMap.Load(int3(cell+1,level));
        uint x = rcSplit(u,a+c,b+e);
        uint y = rcSplit(v,x == 0 ? a : b,x == 0 ? c : e);
        cell += uint2(x,y);
    }
    float2 uv = (float2(cell)+float2(u,v)) * gImportance.importanceInvDim;
    return gSceneEnvMap.toWorld(oct_to_ndir_equal_area_unorm(uv));
}
#endif

float3 rcCosine(float3 n, uint key)
{
    float3 t,b;
    branchlessONB(n,t,b);
    float pdf;
    float3 h = sample_cosine_hemisphere_concentric(float2(rcDraw(key),rcDraw(key ^ 0x27d4eb2fu)), pdf);
    return normalize(t*h.x + b*h.y + n*h.z);
}

float rcPower(float a, float b)
{
    return a*a / max(a*a + b*b, 1.e-30f);
}

#ifdef RC_QUAD
float rcLightDistance(float3 p, float3 d)
{
    float t = (CB.quad.y - p.y) / max(d.y, 1.e-20f);
    if (d.y > 0.f && t > 0.f && all(abs(p.xz + t*d.xz - CB.quad.xz) <= .5f*CB.quad.w)) return t;
    return 1.e30f;
}

float rcLightPdf(float t, float cosLight)
{
    return t*t / (CB.quad.w * CB.quad.w * max(cosLight,1.e-10f));
}
#endif

#ifdef RC_FCC_WAVE
#include "FCCWavefront.slang"
#endif

[numthreads(8,8,1)]
void main(uint3 thread : SV_DispatchThreadID, uint lane : SV_GroupIndex)
{
    uint2 pixel = thread.xy;
#ifdef RC_FCC_WAVE
    if (gFccBounce != 0u)
        if (!fccDequeue(thread.xy, lane, 0u, pixel)) return;
#endif
    if (any(pixel >= CB.frameDim)) return;
    uint seed;
    float3 d = normalize(gpisCameraRay(pixel, CB.frameDim, CB.frameSeed, CB.cameraU, CB.cameraV, CB.cameraW, seed));
    uint fieldSeed = 0;
#if defined(RC_MARCH3D) || defined(RC_FCC)
    // Keep a single field throughout the path. Shared mode replays the
    // frame seed used by the corresponding cache generation pass.
    uint pixelID = pixel.y * CB.frameDim.x + pixel.x;
    fieldSeed = CB.marchShared != 0 ? CB.realizationSeed :
        latticeHash(pixelID ^ latticeHash(CB.realizationSeed + 0xd1b54a35u));
#endif
    float3 o = CB.cameraPosition;
    float3 L = 0.f, weight = 1.f;
    float escapeWeight = 1.f;
#ifdef RC_QUAD
    float lastPdf = 0.f;
    bool sunOn = true;
#else
    bool sunOn = any(CB.irradiance > 0.f);
#endif
    // One NEE proposal per non-delta vertex. Environment and square-light
    // proposals compete with BSDF sampling, a directional key is a delta.
    float pEnv = CB.useMIS != 0 && CB.sky > 0.f ? (sunOn ? .25f : 1.f) : 0.f;
#ifdef RC_FCC_WAVE
    uint4 ranks = uint4(0u);
    bool survived = false;
    if (gFccBounce != 0u)
    {
        FCCPath path = gFccPaths[pixelID];
        o = path.origin.xyz;
        d = path.direction.xyz;
        weight = path.throughput.xyz;
        escapeWeight = path.throughput.w;
#ifdef RC_QUAD
        lastPdf = path.origin.w;
#endif
        L = gOutput[pixel].xyz;
    }
    uint bounce = gFccBounce;
    do
#else
    [loop] for (uint bounce = 0; bounce <= CB.maxScatters; ++bounce)
#endif
    {
        float plane = CB.primary != 0 ? 1.e30f : rcGround(o,d);
        float limit = plane;
#ifdef RC_QUAD
        float emitter = CB.primary != 0 ? 1.e30f : rcLightDistance(o,d);
        limit = min(limit,emitter);
#endif
        RCHit hit;
#if defined(RC_FCC_PIECES) && !defined(RC_FCC_WAVE)
        // The coefficient fallback stays specialized for closest hits:
        // a dynamic shadow mode slows down on-the-fly M6 assembly.
        // At the depth limit a surface or ground contributes no light.
        bool terminal = bounce == CB.maxScatters;
        if (terminal && plane == limit && (plane < 1.e30f || CB.sky == 0.f)) break;
        bool surface = rcTrace(o,d,limit,terminal,fieldSeed,hit);
        if (surface && terminal) break;
#else
        bool surface = rcTrace(o,d,limit,false,fieldSeed,hit);
#endif
#if defined(RC_MARCH3D) || defined(RC_FCC)
        if (surface && hit.id == kRCAbsorbed)
        {
            if (CB.primary != 0) { gOutput[pixel] = float4(0.f,0.f,0.f,CB.distance != 0 ? -1.f : 0.f); return; }
            break;
        }
#endif
#ifdef RC_QUAD
        if (!surface && emitter < plane)
        {
            float mis = lastPdf > 0.f ? rcPower(lastPdf,(1.f-pEnv)*rcLightPdf(emitter,d.y)) : 1.f;
            L += weight * mis * CB.quadLe;
            break;
        }
#endif
        bool floorHit = !surface && plane < 1.e30f;
        if (!surface && !floorHit)
        {
            if (CB.primary != 0)
            {
                gOutput[pixel] = float4(0.f,0.f,0.f,CB.distance != 0 ? -1.f : 0.f);
                return;
            }
            L += weight * escapeWeight * rcSky(d);
            break;
        }
        if (bounce == CB.maxScatters) break;

        uint key = latticeHash(seed ^ ((bounce+1)*0x9e3779b9u));
        float3 n, albedo;
        float2 rm = float2(1.f,0.f);
        float eps = 1.e-5f;
        if (floorHit)
        {
            o += plane*d;
            o.y = gField.groundY;
            n = float3(0,1,0);
            albedo = tabulatedGroundColor(o,CB.ground);
        }
        else
        {
            o += d*hit.t;
            float n2 = dot(hit.gradient,hit.gradient);
            n = n2 > 0.f ? hit.gradient * rsqrt(n2) : -d;
            if (dot(d,n) > 0.f) n = -n;
            float4 object = gField.clipLevels[hit.id];
            SdfMaterialHit info = {};
            info.objectIndex = int(hit.id);
            info.indexPoint = (o - object.xyz)/object.w;
            if (gField.objectCells[hit.id].w == 1) info.localEll = rcParameters(o,hit.id).y;
            albedo = sdfHitAlbedo(info,true,key,rm);
            eps = max(1.e-6f, object.w * .01f);
        }
        if (CB.primary != 0)
        {
            gOutput[pixel] = float4(CB.normals != 0 ? n : albedo, CB.distance != 0 ? hit.t : 1.f);
            return;
        }
        o += eps*n;
#ifdef RC_CONDUCTOR
        // Delta reflection. The tabulated metal tint is the RGB normal-incidence reflectance.
        if (!floorHit)
        {
            weight *= evalFresnelSchlick(albedo, float3(1.f), saturate(dot(n,-d)));
            d = normalize(reflect(d,n));
            escapeWeight = 1.f;
#ifdef RC_QUAD
            lastPdf = 0.f;
#endif
#ifdef RC_FCC_WAVE
            survived = true;
#endif
            continue;
        }
#endif
#if defined(RC_LAMBERT) || defined(RC_CONDUCTOR)
        bool diffuse = true;
#else
        bool diffuse = floorHit;
#endif
        GPISOpaqueBSDF bsdf = makeGPISBSDF(albedo,rm,dot(n,-d));
        if (sunOn || pEnv > 0.f)
        {
            bool env = pEnv > 0.f && rcDraw(key ^ 0x8a166efdu) < pEnv;
            float3 l = CB.sun;
            float shadowLimit = 1.e30f;
            float lightPdf = 1.f-pEnv;
            float3 light = CB.irradiance;
            bool continuous = env;
            if (env)
            {
#ifdef RC_ENV_IMPORTANCE
                l = rcEnvDirection(key ^ 0x93c467e3u);
                lightPdf = pEnv * rcEnvPdf(l);
#else
                l = rcCosine(n,key ^ 0x93c467e3u);
                lightPdf = pEnv * saturate(dot(n,l)) * .31830988618f;
#endif
                light = rcSky(l);
#ifdef RC_QUAD
                if (rcLightDistance(o,l) < 1.e30f) light = 0.f;
#endif
            }
#ifdef RC_QUAD
            else
            {
                float2 uv = float2(rcDraw(key ^ 0x39a92f0bu),rcDraw(key ^ 0x4122d5e1u)) - .5f;
                float3 offset = CB.quad.xyz + CB.quad.w*float3(uv.x,0.f,uv.y) - o;
                shadowLimit = length(offset);
                l = offset / max(shadowLimit,1.e-20f);
                lightPdf *= rcLightPdf(shadowLimit,l.y);
                light = l.y > 0.f ? CB.quadLe : float3(0.f);
                continuous = true;
            }
#endif
            float cosL = dot(n,l);
            if (cosL > 0.f && rcGround(o,l) >= shadowLimit && any(light > 0.f))
            {
#ifndef RC_FCC_WAVE
                RCHit unused;
                if (!rcTrace(o,l,shadowLimit,true,fieldSeed,unused))
#endif
                {
                    float pdf = cosL * .31830988618f;
                    float3 response = albedo * pdf;
                    if (!diffuse) response = evalGPISBSDF(bsdf,n,-d,l,pdf);
                    if (continuous) light *= rcPower(lightPdf,pdf);
                    float3 direct = weight * response * light / max(1.e-20f,lightPdf);
#ifdef RC_FCC_WAVE
                    uint bin = fccRayBin(o,l,shadowLimit);
                    if (bin == kFccMissBin) L += direct;
                    else
                    {
                        FCCShadow query;
                        query.origin = float4(o,shadowLimit);
                        query.direction = float4(l,0.f);
                        query.contribution = float4(direct,0.f);
                        gFccShadows[pixelID] = query;
                        ranks.zw = fccEnqueue(bin,1u);
                    }
#else
                    L += direct;
#endif
                }
            }
        }

        float3 next, bsdfWeight;
        if (diffuse)
        {
            next = rcCosine(n,key ^ 0x4831a73bu);
            bsdfWeight = albedo;
        }
        else if (!sampleGPISBSDF(bsdf,n,-d,key,next,bsdfWeight)) break;
        float cosPdf = max(0.f,dot(n,next)) * .31830988618f;
        float pdf = cosPdf;
        if (!diffuse) evalGPISBSDF(bsdf,n,-d,next,pdf);
#ifdef RC_ENV_IMPORTANCE
        escapeWeight = pEnv > 0.f ? rcPower(pdf,pEnv*rcEnvPdf(next)) : 1.f;
#else
        escapeWeight = pEnv > 0.f ? rcPower(pdf,pEnv*cosPdf) : 1.f;
#endif
#ifdef RC_QUAD
        lastPdf = pdf;
#endif
        weight *= bsdfWeight;
        d = next;
#ifdef RC_FCC_WAVE
        survived = true;
#endif
    }
#ifdef RC_FCC_WAVE
    while (false);
    if (survived && bounce + 1u == CB.maxScatters)
    {
        // At the depth limit a surface or ground contributes nothing.
        // Evaluate the remaining radiance once and queue only visibility.
        float plane = rcGround(o,d);
        float limit = 1.e30f;
        float3 terminal = float3(0.f);
#ifdef RC_QUAD
        limit = rcLightDistance(o,d);
        if (limit < plane)
        {
            float mis = lastPdf > 0.f ? rcPower(lastPdf,(1.f-pEnv)*rcLightPdf(limit,d.y)) : 1.f;
            terminal = weight * mis * CB.quadLe;
        }
        else
#endif
        if (plane >= 1.e30f) terminal = weight * escapeWeight * rcSky(d);
        if (any(terminal != 0.f))
        {
            uint bin = fccRayBin(o,d,limit);
            if (bin == kFccMissBin && ranks.z == 0u) L += terminal;
            else
            {
                // Same 3 x float4 layout as FCCShadow. Stream 0 is
                // resolved after direct light, preserving addition order.
                FCCPath path;
                path.origin = float4(o,limit);
                path.direction = float4(d,0.f);
                path.throughput = float4(terminal,0.f);
                gFccPaths[pixelID] = path;
                if (bin == kFccMissBin) bin += pixelID & 127u;
                ranks.xy = fccEnqueue(bin,0u);
            }
        }
    }
    else if (survived)
    {
        uint bin = fccRayBin(o,d,1.e30f);
        // Keep a queued path when a pending light sample must be added
        // first, or when the ground or the emitter is still reachable.
        bool escape = bin == kFccMissBin && ranks.z == 0u && rcGround(o,d) >= 1.e30f;
#ifdef RC_QUAD
        escape = escape && rcLightDistance(o,d) >= 1.e30f;
#endif
        if (escape) L += weight * escapeWeight * rcSky(d);
        else
        {
            FCCPath path;
            path.origin = float4(o,0.f);
#ifdef RC_QUAD
            path.origin.w = lastPdf;
#endif
            path.direction = float4(d,0.f);
            path.throughput = float4(weight,escapeWeight);
            gFccPaths[pixelID] = path;
            if (bin == kFccMissBin) bin += pixelID & 127u;
            ranks.xy = fccEnqueue(bin,0u);
        }
    }
    // A terminated path can still have a pending direct-light sample.
    gFccRanks[pixelID] = ranks;
#endif
    gOutput[pixel] = float4(L,1.f);
}
