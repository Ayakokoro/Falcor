// X runs across the folds, Z along them. The two images are parameterized
// by projected fabric coordinates, independent of the camera and lighting.
struct WeaveParameters
{
    int2 size;
    float2 ell; // yarn, fold
    float effectiveEll, shortVariance, eta, slope, beta;
    uint mode, dual;
};
uniform WeaveParameters gWeave;
Texture2D<float4> gWeaveAtlas;

float3 weaveMetric()
{
    return float3(1.f, gWeave.eta, gWeave.eta);
}

// Var(dG_L/dx) / Var(dG/dx). This also gives the least-squares attenuation
// of the slope coefficient when the two frequencies cannot be separated.
float weaveFoldFraction()
{
    float ratio = gWeave.effectiveEll / gWeave.ell.y;
    return saturate((1.f - gWeave.shortVariance) * ratio * ratio);
}

float3 weavePanel(float2 uv, int side)
{
    float2 tc = saturate(uv) * float2(gWeave.size - 1);
    int2 a = int2(tc), b = min(a + 1, gWeave.size - 1);
    a.x += side * gWeave.size.x;
    b.x += side * gWeave.size.x;
    float2 f = frac(tc);
    // The hardware decodes the sRGB texels before this bilinear interpolation.
    float3 row0 = lerp(gWeaveAtlas.Load(int3(a, 0)).rgb, gWeaveAtlas.Load(int3(b.x, a.y, 0)).rgb, f.x);
    float3 row1 = lerp(gWeaveAtlas.Load(int3(a.x, b.y, 0)).rgb, gWeaveAtlas.Load(int3(b, 0)).rgb, f.x);
    return lerp(row0, row1, f.y);
}

float3 weaveAlbedo(SdfMaterialHit hit)
{
    // The backing uses the solid border ink, as on the closed mesh.
    if (hit.meanGradient.y < 0.f) return weavePanel(float2(0.f), 0);
    float2 uv = hit.indexPoint.xz / gField.validCells[0].xz;
    float3 a = weavePanel(uv, 0);
    float3 b = weavePanel(uv, 1);
    if (gWeave.mode == 0u) return .5f * (a + b);
    bool split = gWeave.dual != 0u && (gWeave.mode == 2u || gWeave.mode == 4u);
    float d = (split ? hit.foldSlope : hit.residualGradient.x) / gWeave.slope;
    if (gWeave.mode >= 3u)
        return lerp(a, b, 1.f / (1.f + exp(clamp(-gWeave.beta * d, -60.f, 60.f))));

    // The two fold faces have equal projected width and normalized slopes
    // -1 and +1. Their logit regression has a closed form at every UV.
    a = clamp(a, 1.e-4f, 1.f - 1.e-4f);
    b = clamp(b, 1.e-4f, 1.f - 1.e-4f);
    float3 ua = log(a / (1.f - a)), ub = log(b / (1.f - b));
    float slope = split ? d : d * weaveFoldFraction();
    float3 u = .5f * ((ua + ub) + slope * (ub - ua));
    return 1.f / (1.f + exp(clamp(-u, -60.f, 60.f)));
}
