/*
 * CubicCrossing.slang contains an altered GPU implementation of the
 * crossing algorithm of sparse-conv-gpis-tungsten.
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
#ifndef GPIS_CUBIC_CROSSING
#define GPIS_CUBIC_CROSSING

// Shared by the ray lattice and the FCC field. The segment parameter is in [0,1].
float4 latticeHermite(float2 left, float2 right)
{
    float difference = right.x - left.x;
    return float4(left, 3.f * difference - 2.f * left.y - right.y, left.y + right.y - 2.f * difference);
}

float2 latticePolynomialJet(float4 p, float u)
{
    return float2(((p.w * u + p.z) * u + p.y) * u + p.x, (3.f * p.w * u + 2.f * p.z) * u + p.y);
}

float latticeInteriorCut(float u)
{
    return u > 0.f && u < 1.f ? u : 1.f;
}

// Split at the derivative roots and search the resulting monotone intervals in
// order. Sampling only the two voxel faces would miss a thin negative pocket.
bool latticeFirstDowncrossing(float4 p, float endValue, inout bool positiveOnLeft, out float uHit, bool anyHit = false)
{
    uHit = 0.f;
    float4 controls = float4(p.x, p.x + p.y / 3.f, p.x + (2.f * p.y + p.z) / 3.f, endValue);
    float margin = 8e-7f * dot(abs(p), float4(1.f));
    if (all(controls > margin) || all(controls < -margin))
    {
        positiveOnLeft = controls.x > 0.f;
        return false;
    }
    float2 cuts = 1.f;
    float3 derivative = float3(3.f * p.w, 2.f * p.z, p.y);
    float scale = max(abs(derivative.x), max(abs(derivative.y), abs(derivative.z)));
    if (scale > 0.f) derivative /= scale;
    if (derivative.x == 0.f)
    {
        if (derivative.y != 0.f) cuts.x = latticeInteriorCut(-derivative.z / derivative.y);
    }
    else
    {
        float disc = derivative.y * derivative.y - 4.f * derivative.x * derivative.z;
        if (disc > 0.f)
        {
            float q = -0.5f * (derivative.y + (derivative.y < 0.f ? -sqrt(disc) : sqrt(disc)));
            float r0 = latticeInteriorCut(q / derivative.x);
            float r1 = latticeInteriorCut(derivative.z / q);
            cuts = float2(min(r0, r1), max(r0, r1));
        }
        else if (disc == 0.f)
            cuts.x = latticeInteriorCut(-0.5f * derivative.y / derivative.x);
    }
    float lo = 0.f;
    float left = p.x;
    [unroll]
    for (int i = 0; i < 3; ++i)
    {
        float hi = i == 0 ? cuts.x : (i == 1 ? cuts.y : 1.f);
        float right = hi == 1.f ? endValue : latticePolynomialJet(p, hi).x;
        if (right < 0.f && (left > 0.f || (left == 0.f && positiveOnLeft)))
        {
            // A shadow query only needs the existence of a crossing in
            // this monotone interval. All preceding tests stay identical.
            if (anyHit) return true;
            if (left == 0.f) { uHit = lo; return true; }
            [unroll]
            for (uint step = 0; step < 16; ++step)
            {
                float mid = 0.5f * (lo + hi);
                if (latticePolynomialJet(p, mid).x > 0.f) lo = mid;
                else hi = mid;
            }
            uHit = 0.5f * (lo + hi);
            return true;
        }
        if (right != 0.f) positiveOnLeft = right > 0.f;
        else if (left != 0.f) positiveOnLeft = left > 0.f;
        if (hi == 1.f) break;
        lo = hi;
        left = right;
    }
    return false;
}

#endif
