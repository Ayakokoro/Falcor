/*
 * LatticeNoise.slang and Intersection.slang are altered GPU implementations of
 * the lattice noise and crossing algorithms of sparse-conv-gpis-tungsten.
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
#include "GPISCameraRay.slang"

struct LatticeKernel
{
    uint nonstationary;
    float2 lengthScale;
    float2 amplitude;
    float2 heightRange;
    float latticeSpacingInEll;
    float kernelRadiusInEll;
    int stationaryRadius; // Radius rounded up to a whole lattice interval.
    float2 stationaryInvVariance; // Inverse squared norms of the value and slope rows.
};

StructuredBuffer<float2> gStationaryWeights; // Value and cell-coordinate slope at nonnegative offsets.

// Adjacent source indices share a Box-Muller pair. Cell revisits regenerate
// exactly the same coefficients. Both uniforms are strictly inside (0,1).
float2 latticeGaussianPair(int pairIndex, uint seed)
{
    uint key = (uint(pairIndex) * 2u) ^ seed;
    float2 u = (float2(latticeHash(key) >> 9, latticeHash(key ^ 1u) >> 9) + 0.5f) / 8388608.f;
    float s, c;
    sincos(6.28318530718f * u.y, s, c);
    return sqrt(-2.f * log(u.x)) * float2(c, s);
}

float4 latticeHermite(float2 left, float2 right)
{
    float difference = right.x - left.x;
    return float4(left, 3.f * difference - 2.f * left.y - right.y, left.y + right.y - 2.f * difference);
}

float2 latticePolynomialJet(float4 p, float u)
{
    return float2(((p.w * u + p.z) * u + p.y) * u + p.x, (3.f * p.w * u + 2.f * p.z) * u + p.y);
}

bool hasDefaultStencil(LatticeKernel kernel)
{
    return kernel.latticeSpacingInEll == 0.5f && kernel.stationaryRadius == 6;
}

float2 stationaryWeight<let DefaultStencil : bool>(int offset, int radius)
{
    if (DefaultStencil)
    {
        static const float weights[7] = {
            0.631618778f, 0.491905199f, 0.232359563f, 0.066572129f, 0.011568501f, 0.001219311f, 0.f
        };
        float value = weights[min(abs(offset), 6)];
        return float2(value, -0.5f * offset * value);
    }
    float2 w = gStationaryWeights[min(abs(offset), radius)];
    return float2(w.x, offset < 0 ? -w.y : w.y);
}

float2 stationaryPairJet<let DefaultStencil : bool>(int knot, int pair, uint seed, float2 birthCorrection, int radius)
{
    int offset = knot - 2 * pair;
    float2 z = latticeGaussianPair(pair, seed);
    if (pair >= ((1 - radius) >> 1) && pair <= ((radius - 1) >> 1))
        z += float2(dot(stationaryWeight<DefaultStencil>(-2 * pair, radius), birthCorrection),
                    dot(stationaryWeight<DefaultStencil>(-2 * pair - 1, radius), birthCorrection));
    return z.x * stationaryWeight<DefaultStencil>(offset, radius) + z.y * stationaryWeight<DefaultStencil>(offset - 1, radius);
}

// Value and slope in units of one knot interval.
float2 stationaryKnot(int knot, uint seed, float sigma, float2 birthCorrection, LatticeKernel kernel)
{
    if (sigma == 0.f) return 0.f;
    float2 jet = 0.f;
    if (hasDefaultStencil(kernel))
    {
        int firstPair = (knot - 5) >> 1;
        [unroll] for (int k = 0; k < 6; ++k)
            jet += stationaryPairJet<true>(knot, firstPair + k, seed, birthCorrection, 6);
    }
    else
    {
        int radius = kernel.stationaryRadius;
        int firstPair = (knot + 1 - radius) >> 1;
        [loop] for (int k = 0; k < radius; ++k)
            jet += stationaryPairJet<false>(knot, firstPair + k, seed, birthCorrection, radius);
    }
    return sigma * jet;
}

float stationaryWeightVariance<let DefaultStencil : bool>(int index, int radius, float4 hermite)
{
    float w = dot(hermite, float4(stationaryWeight<DefaultStencil>(-index, radius), stationaryWeight<DefaultStencil>(1 - index, radius)));
    return w * w;
}

// Discrete transverse variance follows the same Hermite basis used along the ray.
float stationaryTransverseSD(float u, float sigmaOverEll, LatticeKernel kernel)
{
    float v = 1.f - u;
    float4 h = float4((1.f + 2.f * u) * v * v, u * v * v, (1.f + 2.f * v) * u * u, -v * u * u);
    float variance = 0.f;
    if (hasDefaultStencil(kernel))
    {
        [unroll] for (int j = -5; j <= 6; ++j)
            variance += stationaryWeightVariance<true>(j, 6, h);
    }
    else
    {
        int radius = kernel.stationaryRadius;
        [loop] for (int j = 1 - radius; j <= radius; ++j)
            variance += stationaryWeightVariance<false>(j, radius, h);
    }
    return sigmaOverEll * sqrt(variance);
}

struct LatticeProfile
{
    float sigma;
    float ell;
    float2 gradientY; // d(sigma)/dy, d(ell)/dy
};

LatticeProfile latticeProfile(LatticeKernel kernel, float height, bool inRamp)
{
    float range = kernel.heightRange.y - kernel.heightRange.x;
    float u = saturate((height - kernel.heightRange.x) / range);
    LatticeProfile profile;
    profile.sigma = lerp(kernel.amplitude.x, kernel.amplitude.y, u);
    profile.ell = lerp(kernel.lengthScale.x, kernel.lengthScale.y, u);
    profile.gradientY = inRamp ? float2(kernel.amplitude.y - kernel.amplitude.x,
                                        kernel.lengthScale.y - kernel.lengthScale.x) / range : float2(0.f);
    return profile;
}

// Return the value, the derivative w.r.t. translation along the ray, and the
// partial derivatives w.r.t. local amplitude and width for one coefficient.
float4 varyingWeight(float distance, float spacing, float radiusInEll, LatticeProfile profile)
{
    float x = distance / profile.ell;
    float invTaperWidth = 1.f / min(0.5f, 0.5f * radiusInEll);
    float v = saturate(invTaperWidth * (radiusInEll - abs(x)));
    float window = v * v * (3.f - 2.f * v);
    float gaussian = 0.893243842f * sqrt(spacing / profile.ell) * exp(-x * x);
    float dSigma = gaussian * window;
    float dX = gaussian * (-6.f * invTaperWidth * sign(x) * v * (1.f - v) - 2.f * x * window);
    float scale = profile.sigma / profile.ell;
    return float4(profile.sigma * dSigma, scale * dX, dSigma, scale * (-0.5f * dSigma - x * dX));
}

struct VaryingLatticeSample
{
#ifdef GPIS_JOINT
    // Only the combined noise returned by MultiscaleFlight uses these.
    float angleResponse;
    float2 longJet;
    float2 longResponse;
    float longVariance;
#endif
    float value;
    float slope;   // per world distance along this flight
    float fixedSlope; // axial derivative holding local sigma and ell fixed
    float dY;      // gradient contribution from changing the parameters
    float2 parameterResponse; // partial derivatives with respect to local sigma and ell
#if GPIS_MULTISCALE_ACF || GPIS_SIGNED_PHASE
    float splitResponse; // derivative w.r.t. lane w (ACF split, second length, or mixing angle)
#endif
#if GPIS_FIXED_CLOUD_PAIR
    float transverseVariance; // Each independent component has its own inverse length.
#endif
    float variance;
};

// Condition the finite source vector on its value and its physical axial
// derivative at the start of a reflected flight. Coefficients outside the
// compact birth support keep their prior samples.
struct VaryingBirth
{
#ifdef GPIS_ADAPTIVE_NODES
    float correctionNorm;
#endif
    LatticeProfile profile;
    float2 gains;
    bool active;
    bool centerSlope;
};

float2 observationRow(float4 weights, float x, float2 parameterSlope, bool centerSlope)
{
    // Subtract the part of the derivative proportional to the value analytically.
    // This form has exactly zero slope at x=0 even when the two rows are nearly parallel.
    if (centerSlope)
        return float2(weights.x, weights.y * (1.f - x * parameterSlope.y));
    return float2(weights.x, weights.y + dot(weights.zw, parameterSlope));
}

int2 varyingPairRange(float grid, float radius)
{
    return int2(int(floor(grid - radius)) >> 1, int(ceil(grid + radius)) >> 1);
}

void varyingBirthMoments(LatticeProfile profile, float spacing, float radiusInEll, float2 slope, uint seed, float phase, bool centerSlope,
                         out float2 prior, out float3 gram)
{
    // The constraint stays at physical t=0, i.e. grid coordinate -phase.
    int2 range = varyingPairRange(-phase, radiusInEll * profile.ell / spacing);
    prior = 0.f;
    gram = 0.f;
    [loop]
    for (int pair = range.x; pair <= range.y; ++pair)
    {
        float2 z = latticeGaussianPair(pair, seed);
        [unroll]
        for (int lane = 0; lane < 2; ++lane)
        {
            float distance = (-phase - float(2 * pair + lane)) * spacing;
            float4 weights = varyingWeight(distance, spacing, radiusInEll, profile);
            float2 row = observationRow(weights, distance / profile.ell, slope, centerSlope);
            prior += row * z[lane];
            gram += float3(row.x * row.x, row.x * row.y, row.y * row.y);
        }
    }
}

VaryingBirth varyBirth(LatticeProfile profile, float spacing, float radiusInEll, float directionY, uint seed, float2 target,
                       float phase = 0.f)
{
    VaryingBirth birth = {};
    birth.profile = profile;
    float2 slope = profile.gradientY * directionY;
    float2 prior;
    float3 gram;
    varyingBirthMoments(profile, spacing, radiusInEll, slope, seed, phase, false, prior, gram);
    float2 residual = target - prior;
    float det = gram.x * gram.z - gram.y * gram.y;
    if (det > 1.e-4f * gram.x * gram.z)
        birth.gains = float2(gram.z * residual.x - gram.y * residual.y, gram.x * residual.y - gram.y * residual.x) / det;
    else if (gram.x > 0.f)
    {
        // Narrow support can leave almost all value and slope weight on the central tap.
        // Condition on the value and the centered derivative to avoid cancellation in det.
        birth.centerSlope = true;
        target.y -= (slope.x / profile.sigma - 0.5f * slope.y / profile.ell) * target.x;
        varyingBirthMoments(profile, spacing, radiusInEll, slope, seed, phase, true, prior, gram);
        residual = target - prior;
        float projection = gram.y / gram.x;
        float slopeVariance = gram.z - projection * gram.y;
        birth.gains.y = slopeVariance > 0.f ? (residual.y - projection * residual.x) / slopeVariance : 0.f;
        birth.gains.x = residual.x / gram.x - projection * birth.gains.y;
    }
    else if (gram.z > 0.f)
        birth.gains.y = residual.y / gram.z;
    birth.active = any(birth.gains != 0.f);
#ifdef GPIS_ADAPTIVE_NODES
    // The conditioned coefficients are z + A^T gains. Bound the norm of
    // the actual correction by the two observation row norms. This also
    // covers a centered slope and nearly dependent constraints.
    birth.correctionNorm = 1.0001f * dot(abs(birth.gains), sqrt(gram.xz));
#endif
    return birth;
}

float2 varyingCoefficientPair(int pair, float spacing, float radiusInEll, float directionY, uint seed, VaryingBirth birth,
                              float phase)
{
    float2 z = latticeGaussianPair(pair, seed);
    if (birth.active)
    {
        [unroll]
        for (int lane = 0; lane < 2; ++lane)
        {
            float distance = (-phase - float(2 * pair + lane)) * spacing;
            if (abs(distance) < radiusInEll * birth.profile.ell)
            {
                float4 b = varyingWeight(distance, spacing, radiusInEll, birth.profile);
                z[lane] += dot(observationRow(b, distance / birth.profile.ell, directionY * birth.profile.gradientY, birth.centerSlope),
                               birth.gains);
            }
        }
    }
    return z;
}

void accumulateVaryingPair(int pair, float2 z, float grid, float spacing, float radiusInEll, LatticeProfile profile,
                           inout float4 sum, inout float variance)
{
    [unroll]
    for (int lane = 0; lane < 2; ++lane)
    {
        float distance = (grid - float(2 * pair + lane)) * spacing;
        float4 w = varyingWeight(distance, spacing, radiusInEll, profile);
        sum += z[lane] * w;
        variance += w.x * w.x;
    }
}

VaryingLatticeSample finishVaryingSample(float4 sum, float variance, float directionY, LatticeProfile profile)
{
    VaryingLatticeSample sample = {};
    sample.value = sum.x;
    sample.fixedSlope = sum.y;
    sample.dY = dot(sum.zw, profile.gradientY);
    sample.parameterResponse = sum.zw;
    sample.slope = sum.y + directionY * sample.dY;
    sample.variance = variance;
    return sample;
}

VaryingLatticeSample varyingSample(float t, float spacing, float radiusInEll, float directionY, LatticeProfile profile,
                                   uint seed, VaryingBirth birth, float phase = 0.f)
{
    float grid = t / spacing - phase;
    int2 range = varyingPairRange(grid, radiusInEll * profile.ell / spacing);
    float4 sum = 0.f;
    float variance = 0.f;
    [loop]
    for (int pair = range.x; pair <= range.y; ++pair)
    {
        float2 z = varyingCoefficientPair(pair, spacing, radiusInEll, directionY, seed, birth, phase);
        accumulateVaryingPair(pair, z, grid, spacing, radiusInEll, profile, sum, variance);
    }
    return finishVaryingSample(sum, variance, directionY, profile);
}

#if GPIS_GRADIENT_MOMENTS
// Condition a world-space gradient with covariance variance * Q on its
// derivative along the unit ray axis. z contains two independent N(0,1) draws.
float3 latticeConditionedGradient(float3 axis, float3 baseGradient, float axialSlope, float variance,
                                  float3 diagonal, float3 offDiagonal, float2 z)
{
    // Normalize Q before forming the Schur complement to keep the determinant
    // independent of the scene's length scale. Off-diagonals are xy, xz, yz.
    float scale = max(diagonal.x, max(diagonal.y, diagonal.z));
    if (!(scale > 0.f)) return baseGradient + (axialSlope - dot(baseGradient, axis)) * axis;
    float3 diag = diagonal / scale;
    float3 off = offDiagonal / scale;
    float3x3 Q = float3x3(diag.x, off.x, off.y,
                          off.x, diag.y, off.z,
                          off.y, off.z, diag.z);
    float3 qd = mul(Q, axis);
    float projected = dot(axis, qd);
    // A zero-variance axis conveys no information about the two free components.
    float3 gain = projected > 0.f ? qd / projected : axis;
    float3 gradient = baseGradient + gain * (axialSlope - dot(baseGradient, axis));

    float3 t = normalize(cross(axis, abs(axis.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0)));
    float3 b = cross(axis, t);
    float3 qt = mul(Q, t) - gain * dot(qd, t);
    float3 qb = mul(Q, b) - gain * dot(qd, b);
    float2 ab = max(0.f, float2(dot(t, qt), dot(b, qb)));
    float bound = sqrt(ab.x * ab.y);
    float xy = clamp(dot(t, qb), -bound, bound);
    // Symmetric PSD square root (C + sqrt(det C) I) / sqrt(tr C + 2 sqrt(det C)).
    // It remains well-defined for rank one, without dividing by a small pivot.
    float rootDet = sqrt(max(0.f, ab.x * ab.y - xy * xy));
    float norm2 = ab.x + ab.y + 2.f * rootDet;
    if (norm2 > 0.f && variance > 0.f)
    {
        float2 noise = ((ab + rootDet) * z + xy * z.yx) * rsqrt(norm2);
        gradient += sqrt(variance) * sqrt(scale) * (noise.x * t + noise.y * b);
    }
    // Remove roundoff along the ray so shading and subsequent flights agree
    // with the derivative of the same cubic that produced this root.
    return gradient + (axialSlope - dot(gradient, axis)) * axis;
}
#endif

float3 latticeRawSurfaceGradient(float3 axis, float3 meanGradient, float axialSlope, float responseY, float transverseSD, uint seed)
{
    float3 tangent = normalize(cross(axis, abs(axis.z) < 0.9f ? float3(0, 0, 1) : float3(0, 1, 0)));
    float3 bitangent = cross(axis, tangent);
    float2 z = latticeGaussianPair(0, latticeHash(seed ^ 0x7c8a3579u));
    float3 gradient = meanGradient + float3(0.f, responseY, 0.f);
    gradient += (axialSlope - dot(gradient, axis)) * axis + transverseSD * (tangent * z.x + bitangent * z.y);
    return gradient;
}

float3 latticeSurfaceGradient(float3 axis, float3 meanGradient, float axialSlope, float responseY, float transverseSD, uint seed)
{
    float3 gradient = latticeRawSurfaceGradient(axis, meanGradient, axialSlope, responseY, transverseSD, seed);
    return dot(gradient, gradient) > 0.f ? gradient : -axis;
}
