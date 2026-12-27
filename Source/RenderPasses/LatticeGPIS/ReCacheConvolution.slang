/*
 * Altered GPU implementation of Chen et al.'s ConvolutionRealization3D
 * and Tungsten's UniformSampler, with the ReCache-GPIS §3.2 corrections.
 *
 * Copyright (c) 2014 Benedikt Bitterli <benedikt.bitterli (at) gmail (dot) com>
 *
 * This software is provided 'as-is', without any express or implied warranty.
 * In no event will the authors be held liable for any damages arising from
 * the use of this software.
 *
 * Permission is granted to anyone to use this software for any purpose,
 * including commercial applications, and to alter it and redistribute
 * it freely, subject to the following restrictions:
 *
 *     1. The origin of this software must not be misrepresented; you
 *        must not claim that you wrote the original software. If you
 *        use this software in a product, an acknowledgment in the
 *        product documentation would be appreciated but is not required.
 *
 *     2. Altered source versions must be plainly marked as such, and
 *        must not be misrepresented as being the original software.
 *
 *     3. This notice may not be removed or altered from any source
 *        distribution.
 */
#ifndef RC_CONVOLUTION_SLANG
#define RC_CONVOLUTION_SLANG

// Preserve the original stream, including its first draw, for paired comparisons.
static const uint kSplats = 10;

uint rcSpread(uint x)
{
    x &= 0x3ffu;
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x << 8)) & 0x0300f00fu;
    x = (x | (x << 4)) & 0x030c30c3u;
    return (x | (x << 2)) & 0x09249249u;
}

float rcRandom(inout uint64_t state)
{
    uint64_t old = state;
    state = old * 6364136223846793005ULL + 1ULL;
    uint v = uint(((old >> 18) ^ old) >> 27);
    uint r = uint(old >> 59);
    uint bits = (v >> r) | (v << ((0u - r) & 31u));
    return asfloat((bits >> 9) | 0x3f800000u) - 1.f;
}

uint64_t rcCellState(int3 cell, uint levelSeed)
{
    uint3 c = uint3(cell + 1);
    uint morton = (rcSpread(c.x) << 2) | (rcSpread(c.y) << 1) | rcSpread(c.z);
    // Extend the 10-bit Morton seed only for cells outside its range.
    uint3 high = c >> 10;
    uint extra = latticeHash(high.x ^ (high.y * 0x9e3779b9u) ^ (high.z * 0x7f4a7c15u));
    return uint64_t((morton + levelSeed) ^ extra);
}

float4 rcImpulse(int3 cell, inout uint64_t state)
{
    float3 p;
    p.z = rcRandom(state);
    p.y = rcRandom(state);
    p.x = rcRandom(state);
    float phi = 6.28318530718f * rcRandom(state);
    float weight = sqrt(-2.f * log(1.f - rcRandom(state))) * cos(phi);
    return float4(float3(cell) + p, weight);
}

uint rcLevelSeed(uint seed, uint id, uint octave)
{
    return latticeHash(seed + id * 0x85ebca6bu + 0x1cda39a1u) ^ (octave * 0x9e3779b9u);
}

float2 rcBlend(float ell, float ellMin, out uint level)
{
    level = uint(max(0.f, floor(log2(ell / ellMin))));
    float a = saturate(ell / (ellMin * exp2(float(level))) - 1.f);
    if (a < 1e-3f) a = 0.f;
    if (a > 1.f - 1e-3f) a = 1.f;
    return float2(1.f - a, 2.f * a) / (1.f + a);
}

float4 rcContribution(float4 impulse, float3 p, float scale)
{
    float3 d = impulse.xyz - p;
    float q = dot(d, d) * scale;
    float value = q < 4.5f ? impulse.w * exp2(-1.44269504089f * q) : 0.f;
    return float4(1.f, d) * value;
}

float4 rcNormalize(float4 sum, float w, float invEll, float ell)
{
    // Same frozen local parameters for the value and the shading gradient.
    float norm = w * 0.71270547035f * sqrt(invEll * invEll * invEll / float(kSplats));
    return norm * float4(sum.x, sum.yzw * (2.f * invEll / ell));
}

// Direct world-space evaluation at an arbitrary offset from the field origin.
// No corner interpolation, no cache and no dependence on ray order.
float4 rcDirectNoise(float3 offset, float sigma, float ell, float ellMin, uint id, uint realizationSeed)
{
    if (sigma <= 0.f) return 0.f;
    ell = max(ell, ellMin);
    uint first;
    float2 weights = rcBlend(ell, ellMin, first);
    float4 noise = 0.f;
    [loop] for (uint i = 0; i < 2; ++i)
    {
        if (weights[i] == 0.f) continue;
        uint octave = first + i;
        uint seed = rcLevelSeed(realizationSeed, id, octave);
        float cellWidth = 2.12132034356f * ellMin * exp2(float(octave));
        float3 p = offset / cellWidth;
        float radius = 2.12132034356f * ell / cellWidth;
        int3 lo = int3(floor(p - radius)), hi = int3(floor(p + radius));
        float invEll = cellWidth / ell;
        float4 sum = 0.f;
        [loop] for (int z = lo.z; z <= hi.z; ++z)
        [loop] for (int y = lo.y; y <= hi.y; ++y)
        [loop] for (int x = lo.x; x <= hi.x; ++x)
        {
            int3 cell = int3(x,y,z);
            // Discard cells outside the spherical support before generating any impulses.
            float3 delta = p - clamp(p, float3(cell), float3(cell + 1));
            if (dot(delta,delta) > radius*radius + 1.e-5f) continue;
            uint64_t state = rcCellState(cell, seed);
            [loop] for (uint k = 0; k < kSplats; ++k)
            {
                float4 impulse = rcImpulse(cell, state);
                sum += rcContribution(impulse, p, invEll * invEll);
            }
        }
        noise += rcNormalize(sum, sigma * weights[i], invEll, ell);
    }
    return noise;
}
#endif
