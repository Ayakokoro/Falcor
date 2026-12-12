// Directional extinction and conductor scattering for locally isotropic
// tabulated GPIS fields. See Huang et al., Macrofacet Theory, Sec. 4.2.
float statPdf(float x) { return .3989422804f * exp(-.5f * x * x); }

// Normal CDF. Evaluate the smaller tail directly to avoid cancellation.
float statCdf(float x)
{
    float t = rcp(1.f + .2316419f * abs(x));
    float tail = statPdf(x) * t * (.319381530f + t * (-.356563782f +
        t * (1.781477937f + t * (-1.821255978f + t * 1.330274429f))));
    return x < 0.f ? tail : 1.f - tail;
}

float statLogCdf(float x)
{
    if (x < -5.f) return -.5f * x*x - .91893853f - log(-x - rcp(x));
    return log(statCdf(x));
}

// Negative tails of the first and third positive Gaussian moments.
// Backward recurrence for I_j / I_(j-1) avoids subtracting nearly equal terms.
float2 statTailMoments(float e)
{
    float r = .5f*e + sqrt(.25f*e*e + 9.f);
    [unroll] for (int j = 8; j >= 4; --j) r = float(j)/(r-e);
    float r3 = 3.f/(r-e), r2 = 2.f/(r3-e), r1 = 1.f/(r2-e);
    float first = statPdf(e)*r1/(r1-e);
    return float2(first, first*r2*r3);
}

// D(h) = integral r^3 p_gradient(r h) dr, r >= 0, in units of the
// local gradient standard deviation. D/(4 A) is the ideal conductor
// directional response. Callers apply Fresnel and visibility separately.
float statKeyResponse(float3 m, float3 h, float projected, float roughness)
{
    // Approximate the finite GGX lobe with a Gaussian angular width.
    float alpha = roughness * roughness;
    float scale = sqrt(1.f + alpha * alpha * dot(m,m));
    float3 q = m / scale;
    float e = dot(q,h);
    if (e < -8.f) return 0.f;
    float3 delta = q - e*h;
    float moment = e*(e*e + 3.f)*statCdf(e) + (e*e + 2.f)*statPdf(e);
    if (e < -2.5f) moment = statTailMoments(e).y;
    float D = .159154943f * exp(-.5f * dot(delta, delta)) * max(moment, 0.f);
    return scale * D / (4.f * projected);
}

struct MacroSegment
{
    float3 m;
    float z, u, dz, cdf, area, tau;

    // Invert the same piecewise optical depth used for shadow transmission.
    float eventFraction(float target)
    {
        if (abs(dz) <= .02f) return saturate(target / tau);
        float left = z + .5f*dz;
        float goal = statLogCdf(left) - target * (u / area);
        float lo = 0.f, hi = 1.f;
        [loop] for (int i = 0; i < 12; ++i)
        {
            float mid = .5f*(lo+hi);
            if ((statLogCdf(left - dz*mid) > goal) == (dz > 0.f)) lo = mid;
            else hi = mid;
        }
        return .5f*(lo+hi);
    }
};

bool macroSegment(UnifiedFieldSample p, float3 view, float voxel, float width, out MacroSegment s)
{
    s = {};
    // Locally stationary isotropic kernel. Condition on F=0, retaining
    // the amplitude derivative. m is in units s = sigma / ell, so
    // chi = phi(z)/Phi(z) * E[(v.G)+] / ell for G ~ N(m,I).
    float sigma = max(p.value.y, 1.e-12f);
    float ell = p.value.z;
    float z = p.value.x / sigma;
    float3 dMu = float3(p.dx.x, p.dy.x, p.dz.x);
    float3 dSigma = float3(p.dx.y, p.dy.y, p.dz.y);
    float3 m = ((dMu - z * dSigma) / voxel) * (ell / sigma);
    float u = dot(m, view);
    float dz = u * (width / ell);
    if (u < -5.f || z - .5f * abs(dz) > 6.f) return false;
    // Integrate the hazard over the locally linear z(t). Midpoint
    // sampling alone can step over an arbitrarily narrow transition.
    float cdf = statCdf(u);
    float area = u < -2.5f ? statTailMoments(u).x : u*cdf + statPdf(u);
    float tau;
    if (abs(dz) > .02f)
        tau = (area / u) * (statLogCdf(z + .5f*dz) - statLogCdf(z - .5f*dz));
    else
        tau = (width / ell) * area * (z < -5.f ? -z - rcp(z) : statPdf(z) / statCdf(z));
    s.m = m;
    s.z = z;
    s.u = u;
    s.dz = dz;
    s.cdf = cdf;
    s.area = area;
    s.tau = max(0.f, tau);
    return s.tau > 0.f;
}

float2 statSpan(int id, float3 origin, float3 dir, float limit)
{
    if (id >= int(gField.objectCount)) return float2(1.e30f, 0.f);
    float4 layout = gField.clipLevels[id];
    float2 span = float2(0.f, limit);
    if (!clipBox(origin, dir, layout.xyz, layout.xyz + layout.w*gField.validCells[id], span))
        return float2(1.e30f, 0.f);
    return span;
}
