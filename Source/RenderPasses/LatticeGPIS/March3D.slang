// Uncached Global reference for the local ReCache convolution. Only mean,
// sigma and ell are textures. Path random numbers never advance the field seed.
#include "ReCacheConvolution.slang"

static const uint kRCAbsorbed = 0xffffffffu;

float4 rcDirectField(float3 p, uint id, uint fieldSeed)
{
    float4 object = gField.clipLevels[id];
    float3 uv = ((p - object.xyz) / object.w + .5f) / float3(gField.objectCells[id].xyz + 1);
    float2 params = rcParameters(p, id);
    float4 f = rcDirectNoise(p - object.xyz, params.x, params.y, gField.objectParams[id].x, id, fieldSeed);
    f.x += rcMean(uv, id);
    return f;
}

// March the true object box. A negative value at the clipped box entrance is
// not a crossing. A ray actually spawned in the solid is absorbed.
bool rcTrace(float3 o, float3 d, float limit, bool shadow, uint fieldSeed, out RCHit hit)
{
    hit = {};
    hit.t = limit;
    bool found = false;
    float3 invDir = select(d != 0.f, rcp(d), float3(1.e30f));
    [loop] for (uint id = 0; id < RC_OBJECTS; ++id)
    {
        float4 object = gField.clipLevels[id];
        float3 offset = o - object.xyz;
        float3 size = gField.validCells[id] * object.w;
        float3 low = -offset * invDir, high = (size - offset) * invDir;
        float3 nearT = min(low, high), farT = max(low, high);
        float start = max(0.f, max(nearT.x, max(nearT.y, nearT.z)));
        float stop = min(hit.t, min(farT.x, min(farT.y, farT.z)));
        if (start >= stop) continue;

        float3 entry = o + d * start;
        float prev = rcDirectField(entry, id, fieldSeed).x;
        if (start == 0.f && prev < 0.f)
        {
            hit.id = kRCAbsorbed;
            return true;
        }
        // Numerical reference settings. Sample the last partial step too.
        float stepSize = CB.marchStepInEll * gField.objectParams[id].x;
        float lengthT = stop - start;
#ifdef RC_MEAN_FACES
        RCMeanFaces faces;
        faces.init(entry, d, object);
#endif
        float t = 0.f;
        [loop] while (t < lengthT)
        {
            float next = min(lengthT, t + stepSize);
#ifdef RC_MEAN_FACES
            next = faces.clipStep(t, next);
#endif
            if (next <= t) break;
            float cur = rcDirectField(entry + next*d, id, fieldSeed).x;
            if (prev > 0.f && cur <= 0.f)
            {
                if (shadow) return true;
                // Keep the outside endpoint to avoid starting a secondary
                // ray inside a solid because of the finite root bracket.
                [loop] for (uint j = 0; j < 12; ++j)
                {
                    float mid = .5f * (t + next);
                    if (mid == t || mid == next) break;
                    if (rcDirectField(entry + mid*d, id, fieldSeed).x > 0.f) t = mid;
                    else next = mid;
                }
                hit.id = id;
                hit.t = start + t;
                float3 p = entry + t*d;
                float3 texel = rcp(float3(gField.objectCells[id].xyz + 1));
                float3 uv = ((p - object.xyz) / object.w + .5f) * texel;
                hit.gradient = rcMeanGradient(uv, texel, object.w, id) + rcDirectField(p, id, fieldSeed).yzw;
                found = true;
                break;
            }
            prev = cur;
            t = next;
        }
    }
    return found;
}
