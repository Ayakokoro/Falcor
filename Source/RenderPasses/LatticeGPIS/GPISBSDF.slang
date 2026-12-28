import Rendering.Materials.Fresnel;
import Rendering.Materials.IsotropicGGX;

// Opaque metallic-roughness reflection. All directions point away from the hit.
// The sampled GPIS gradient already supplies the geometric normal variation.
struct GPISOpaqueBSDF
{
    float3 f0;
    float3 diffuseIn;
    float alpha;
    float pSpecular;
    float frostbiteRoughness;
};

GPISOpaqueBSDF makeGPISBSDF(float3 baseColor, float2 rm, float nDotV, bool frostbite = false)
{
    GPISOpaqueBSDF bsdf;
    // Use the same finite-width lower bound as Falcor's StandardBSDF.
    bsdf.alpha = max(rm.x * rm.x, 0.0064f);
    bsdf.f0 = lerp(float3(0.04f), baseColor, rm.y);
    float3 fView = evalFresnelSchlick(bsdf.f0, float3(1.f), saturate(nDotV));
    bsdf.frostbiteRoughness = frostbite ? rm.x : -1.f;
    bsdf.diffuseIn = baseColor * (1.f - rm.y) * (frostbite ? float3(1.f) : 1.f - fView);
    float s = luminance(fView);
    float d = luminance(bsdf.diffuseIn);
    bsdf.pSpecular = d > 0.f ? clamp(s / max(s + d, 1.e-12f), 0.05f, 0.95f) : 1.f;
    return bsdf;
}

// Return f(v,l) * (n.l) and the solid-angle density of the mixture, regardless
// of which lobe proposed l. The sun uses this same evaluation without the PDF.
float3 evalGPISBSDF(GPISOpaqueBSDF bsdf, float3 n, float3 v, float3 l, out float pdf)
{
    pdf = 0.f;
    float nv = saturate(dot(n, v));
    float nl = saturate(dot(n, l));
    if (min(nv, nl) <= 1.e-6f) return float3(0.f);
    float3 h = normalize(v + l);
    float D = evalNdfGGX(bsdf.alpha, saturate(dot(n, h)));
    float G = evalMaskingSmithGGXCorrelated(bsdf.alpha, nv, nl);
    float3 F = evalFresnelSchlick(bsdf.f0, float3(1.f), saturate(dot(v, h)));
    float cosPdf = nl * 0.31830988618f;
    // The factor (v.h) in the visible-normal PDF cancels the reflection Jacobian.
    float specPdf = D * evalG1GGX(bsdf.alpha * bsdf.alpha, nv) / (4.f * nv);
    pdf = (1.f - bsdf.pSpecular) * cosPdf + bsdf.pSpecular * specPdf;
    float3 diffuse = bsdf.diffuseIn * (1.f - evalFresnelSchlick(bsdf.f0, float3(1.f), nl));
    if (bsdf.frostbiteRoughness >= 0.f)
    {
        // FrostbiteDiffuseBRDF.evalWeight in world coordinates, matching StandardMaterial.
        float r = bsdf.frostbiteRoughness;
        float lh = saturate(dot(l, h));
        float fd90 = (.5f + 2.f * lh * lh) * r;
        diffuse = bsdf.diffuseIn * lerp(1.f, 1.f / 1.51f, r)
            * evalFresnelSchlick(1.f, fd90, nv) * evalFresnelSchlick(1.f, fd90, nl);
    }
    return diffuse * cosPdf + F * (D * G / (4.f * nv));
}

bool sampleGPISBSDF(GPISOpaqueBSDF bsdf, float3 n, float3 v, uint flightSeed, out float3 l, out float3 weight, out float pdf)
{
    l = float3(0.f);
    weight = float3(0.f);
    pdf = 0.f;
    if (dot(n, v) <= 1.e-6f) return false;

    // Disjoint keys keep the BSDF proposal independent of the GPIS and material draws.
    uint3 bits = uint3(latticeHash(flightSeed ^ 0xf4b75283u), latticeHash(flightSeed ^ 0x52c9de71u),
                       latticeHash(flightSeed ^ 0x21da5e39u));
    float3 u = (float3(bits >> 9) + 0.5f) / 8388608.f;
    float3 t, b;
    branchlessONB(n, t, b);
    float ignoredPdf;
    if (u.z < bsdf.pSpecular)
    {
        float3 localV = float3(dot(t, v), dot(b, v), dot(n, v));
        float3 h = sampleGGX_VNDF(bsdf.alpha, localV, u.xy, ignoredPdf);
        l = normalize(reflect(-v, normalize(t * h.x + b * h.y + n * h.z)));
    }
    else
    {
        float3 d = sample_cosine_hemisphere_concentric(u.xy, ignoredPdf);
        l = normalize(t * d.x + b * d.y + n * d.z);
    }

    // A VNDF reflection below the surface has zero contribution. Retrying
    // would change the proposal density.
    float3 value = evalGPISBSDF(bsdf, n, v, l, pdf);
    if (!(pdf > 0.f)) return false;
    weight = value / pdf;
    return true;
}

bool sampleGPISBSDF(GPISOpaqueBSDF bsdf, float3 n, float3 v, uint flightSeed, out float3 l, out float3 weight)
{
    float pdf;
    return sampleGPISBSDF(bsdf, n, v, flightSeed, l, weight, pdf);
}
