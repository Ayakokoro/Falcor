#pragma once
#include "HostDeviceShared.slang"

BEGIN_NAMESPACE_FALCOR

// Mirrored by VisibilityMaskFormat.h; host static_asserts check these values.
#ifndef LSV_MASK_RESOLUTION
#define LSV_MASK_RESOLUTION 4
#endif
static const uint kVisibilityMaskResolution = LSV_MASK_RESOLUTION;
static const uint kVisibilityMaskDirectionCount = kVisibilityMaskResolution * kVisibilityMaskResolution;
#ifndef LSV_MASK_SAMPLES
#define LSV_MASK_SAMPLES 32
#endif
static const uint kVisibilityMaskSampleCount = LSV_MASK_SAMPLES;
static const uint kVisibilityMaskMaxLobes = 8;
static const uint kVisibilityMaskWordsPerRecord = kVisibilityMaskDirectionCount * (kVisibilityMaskSampleCount / 32) + 1;

enum class InternalVisibilityMode : uint32_t
{
    Bitmask = 1,
    Off = 2,
};
FALCOR_ENUM_INFO(
    InternalVisibilityMode,
    {
        { InternalVisibilityMode::Bitmask, "Bitmask" },
        { InternalVisibilityMode::Off, "Off" },
    }
);
FALCOR_ENUM_REGISTER(InternalVisibilityMode);

END_NAMESPACE_FALCOR

#if !defined(HOST_CODE)
import Utils.Math.MathHelpers;

// Bilinear neighbors of a direction on the octahedral map of mask texel centers.
struct VisibilityMaskTaps
{
    uint4 ids;
    float4 weights;
};

struct VisibilityMaskPair
{
#if LSV_MASK_SAMPLES > 32
    float2 totals[kVisibilityMaskMaxLobes]; // Joint and outgoing counts, reduced before taking their ratio.
#else
    uint4 incidentMasks;
    uint4 outgoingMasks;
#endif
    float4 outgoingWeights;
    float4 sharedOutgoingWeights;
    float4 residualIncidentWeights;
    float4 conditionalOutgoingWeights;
    uint metadata;
};

struct VisibilityMaskQuery
{
    float value;
    float outgoingSamples; // Effective number of visible samples after angular interpolation.
    bool supported;
};

uint foldedVisibilityMaskIndex(int2 xy)
{
    const int last = int(kVisibilityMaskResolution) - 1;
    if (xy.x < 0 || xy.x > last)
        xy.y = last - xy.y;
    xy.x = clamp(xy.x, 0, last);
    if (xy.y < 0 || xy.y > last)
        xy.x = last - xy.x;
    xy.y = clamp(xy.y, 0, last);
    return uint(xy.y) * kVisibilityMaskResolution + uint(xy.x);
}

VisibilityMaskTaps visibilityMaskTaps(float3 direction)
{
    VisibilityMaskTaps taps = {};
    float norm = dot(abs(direction), float3(1));
    if (!(norm > 0.0f) || !isfinite(norm))
        return taps;

    float2 texel = saturate(ndir_to_oct_unorm(direction)) * kVisibilityMaskResolution - 0.5f;
    int2 base = int2(floor(texel));
    float2 t = frac(texel);
    taps.weights = float4((1.0f - t.x) * (1.0f - t.y), t.x * (1.0f - t.y), (1.0f - t.x) * t.y, t.x * t.y);
    if (all(base >= 0) && all(base < int(kVisibilityMaskResolution) - 1))
    {
        uint first = uint(base.y) * kVisibilityMaskResolution + uint(base.x);
        taps.ids = first + uint4(0, 1, kVisibilityMaskResolution, kVisibilityMaskResolution + 1);
        return taps;
    }

    taps.ids = uint4(foldedVisibilityMaskIndex(base), foldedVisibilityMaskIndex(base + int2(1, 0)),
                     foldedVisibilityMaskIndex(base + int2(0, 1)), foldedVisibilityMaskIndex(base + 1));
    // An octahedral seam can map two neighbors to the same direction. Coalesce before matching incident and outgoing weights.
    [unroll] for (uint a = 0; a < 4; ++a)
    {
        [unroll] for (uint b = a + 1; b < 4; ++b)
        {
            if (taps.ids[a] == taps.ids[b])
            {
                taps.weights[a] += taps.weights[b];
                taps.weights[b] = 0.0f;
            }
        }
    }
    return taps;
}

VisibilityMaskPair makeVisibilityMaskPair(VisibilityMaskTaps incident, VisibilityMaskTaps outgoing, uint metadata)
{
    VisibilityMaskPair pair = {};
    pair.outgoingWeights = outgoing.weights;
    pair.metadata = any(incident.weights > 0.0f) ? metadata : 0;

    // Match as much weight as possible on each shared direction. With equal directions every tap is shared,
    // so joint visibility equals outgoing visibility for every supported lobe.
    float4 sharedIncidentWeights = 0.0f;
    [unroll] for (uint a = 0; a < 4; ++a)
    {
        float4 sameDirection = float4(incident.ids[a] == outgoing.ids);
        float4 shared = sameDirection * min(incident.weights[a], outgoing.weights);
        sharedIncidentWeights[a] = dot(shared, float4(1.0f));
        pair.sharedOutgoingWeights += shared;
    }

    // Distribute the remaining incident weight among outgoing taps in proportion to their remaining weights.
    pair.residualIncidentWeights = max(0.0f, incident.weights - sharedIncidentWeights);
    float4 residualOutgoingWeights = max(0.0f, outgoing.weights - pair.sharedOutgoingWeights);
    float remaining = dot(residualOutgoingWeights, float4(1.0f));
    pair.conditionalOutgoingWeights = remaining > 1e-12f ? residualOutgoingWeights / remaining : float4(0.0f);
    return pair;
}

float2 visibilityMaskCounts(VisibilityMaskPair pair, uint4 incidentMasks, uint4 outgoingMasks, uint bits)
{
    uint4 visible = outgoingMasks & bits;
    float4 outgoingCounts = float4(countbits(visible));
    float4 residualCounts;
    [unroll] for (uint a = 0; a < 4; ++a)
    {
        float4 jointCounts = float4(countbits(visible & incidentMasks[a]));
        residualCounts[a] = dot(pair.conditionalOutgoingWeights, jointCounts);
    }
    float joint = dot(pair.sharedOutgoingWeights, outgoingCounts) + dot(pair.residualIncidentWeights, residualCounts);
    return float2(joint, dot(pair.outgoingWeights, outgoingCounts));
}

VisibilityMaskPair loadVisibilityMaskPair(StructuredBuffer<uint> maskWords, uint first, float3 incidentDirection, float3 outgoingDirection)
{
    VisibilityMaskTaps incident = visibilityMaskTaps(incidentDirection);
    VisibilityMaskTaps outgoing = visibilityMaskTaps(outgoingDirection);
    VisibilityMaskPair pair = makeVisibilityMaskPair(incident, outgoing, maskWords[first + kVisibilityMaskWordsPerRecord - 1]);
#if LSV_MASK_SAMPLES > 32
    uint count = countbits(pair.metadata & 0xffu);
    [loop] for (uint k = 0; k < count; ++k)
    {
        uint begin = kVisibilityMaskSampleCount * k / count;
        uint end = kVisibilityMaskSampleCount * (k + 1) / count;
        float2 totals = 0;
        [loop] for (uint word = begin / 32; word <= (end - 1) / 32; ++word)
        {
            uint base = word * 32;
            uint lo = max(base, begin) - base;
            uint hi = min(base + 32, end) - base;
            uint bits = (0xffffffffu >> (32 - (hi - lo))) << lo;
            uint offset = first + word * kVisibilityMaskDirectionCount;
            uint4 mi, mo;
            [unroll] for (uint t = 0; t < 4; ++t)
            {
                mi[t] = maskWords[offset + incident.ids[t]];
                mo[t] = maskWords[offset + outgoing.ids[t]];
            }
            totals += visibilityMaskCounts(pair, mi, mo, bits);
        }
        pair.totals[k] = totals;
    }
#else
    [unroll] for (uint tap = 0; tap < 4; ++tap)
    {
        pair.incidentMasks[tap] = maskWords[first + incident.ids[tap]];
        pair.outgoingMasks[tap] = maskWords[first + outgoing.ids[tap]];
    }
#endif
    return pair;
}

VisibilityMaskQuery queryVisibilityMask(VisibilityMaskPair pair, uint compactLobe, uint materialLobeCount)
{
    // Unsupported is a bright fallback, not a measured fully visible result.
    VisibilityMaskQuery result = { 1.0f, 0, false };
    uint count = countbits(pair.metadata & 0xffu);
    if (count == 0 || count > kVisibilityMaskMaxLobes || count != materialLobeCount || compactLobe >= count)
        return result;
    if ((pair.metadata & (1u << (8 + compactLobe))) == 0)
        return result;
#if LSV_MASK_SAMPLES > 32
    float2 totals = pair.totals[compactLobe];
#else
    uint begin = kVisibilityMaskSampleCount * compactLobe / count;
    uint end = kVisibilityMaskSampleCount * (compactLobe + 1) / count;
    uint bits = (0xffffffffu >> (kVisibilityMaskSampleCount - (end - begin))) << begin;
    float2 totals = visibilityMaskCounts(pair, pair.incidentMasks, pair.outgoingMasks, bits);
#endif
    result.outgoingSamples = totals.y;
    if (result.outgoingSamples <= 1e-12f)
        return result;

    result.value = saturate(totals.x / result.outgoingSamples);
    result.supported = true;
    return result;
}
#endif
