// CPU reference for the binary micro-CT scan. Rays use voxel units until
// the first-hit distance is exported. Memory is XYZ with Z contiguous.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef _WIN32
#define POPLAR_API extern "C" __declspec(dllexport)
#else
#define POPLAR_API extern "C"
#endif

namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr double infinity = std::numeric_limits<double>::infinity();

struct Vec
{
    double v[3];
    double& operator[](int i) { return v[i]; }
    double operator[](int i) const { return v[i]; }
};

Vec unit(Vec a)
{
    const double s = 1. / std::sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
    return {a[0]*s, a[1]*s, a[2]*s};
}

struct Hit
{
    double t;
    int axis;
    int sign;
};

struct Grid
{
    const uint8_t* solid;
    int n;

    // Outside and air starts only. The cut faces of the scan count as
    // geometry whenever the first voxel after box entry is solid.
    bool trace(Vec o, Vec d, Hit& hit) const
    {
        double t = 0., leave = infinity;
        int face = -1;
        Vec inv;
        for (int i=0; i<3; ++i)
        {
            if (d[i] == 0.)
            {
                if (o[i]<0. || o[i]>=n) return false;
                inv[i] = infinity;
                continue;
            }
            inv[i] = 1. / d[i];
            double a = -o[i]*inv[i], b = (n-o[i])*inv[i];
            if (a>b) std::swap(a,b);
            if (a>t) { t=a; face=i; }
            leave = std::min(leave,b);
        }
        if (t>=leave) return false;

        Vec next, delta;
        int cell[3], step[3], stride[3] = {n*n,n,1};
        for (int i=0; i<3; ++i)
        {
            step[i] = d[i]<0. ? -1 : 1;
            double p = o[i]+t*d[i];
            int j = int(std::floor(p));
            if (p==j && d[i]<0.) --j;
            cell[i] = std::clamp(j,0,n-1);
            delta[i] = std::abs(inv[i]);
            next[i] = d[i]==0. ? infinity : (cell[i]+(step[i]>0)-o[i])*inv[i];
            stride[i] *= step[i];
        }
        int idx = (cell[0]*n+cell[1])*n+cell[2];
        for (;;)
        {
            if (solid[idx] && face>=0)
            {
                hit = {t,face,-step[face]};
                return true;
            }
            face = next[0]<next[1] ? 0 : 1;
            if (next[2]<next[face]) face=2;
            t=next[face];
            if (t>=leave) return false;
            // Advance all axes of a tie so a point contact cannot occlude.
            for (int i=0; i<3; ++i)
            {
                if (next[i]!=t) continue;
                cell[i]+=step[i];
                if (unsigned(cell[i])>=unsigned(n)) return false;
                idx+=stride[i];
                next[i]+=delta[i];
            }
        }
    }
};

// Same per-frame hash and inverse tent CDF as GPISCameraRay.slang.
uint32_t hash32(uint32_t x)
{
    x ^= x>>16;
    x *= 0x7feb352du;
    x ^= x>>15;
    x *= 0x846ca68bu;
    return x^(x>>16);
}

double uniform(uint32_t x) { return ((hash32(x)>>9)+.5)/8388608.; }
double tent(uint32_t x)
{
    double u=uniform(x);
    return u<.5 ? std::sqrt(2.*u)-1. : 1.-std::sqrt(2.*(1.-u));
}

Vec cosineDirection(const Hit& hit, uint32_t stream)
{
    double r2=uniform(stream), phi=2.*pi*uniform(stream+1);
    Vec d;
    d[hit.axis]=hit.sign*std::sqrt(1.-r2);
    d[(hit.axis+1)%3]=std::sqrt(r2)*std::cos(phi);
    d[(hit.axis+2)%3]=std::sqrt(r2)*std::sin(phi);
    return d;
}
}

// Arbitrary single rays for checking DDA against independent slab tests.
POPLAR_API void poplarProbe(const uint8_t* volume, int n, const double* rays, int count, double* out)
{
    Grid grid{volume,n};
    for (int j=0; j<count; ++j, rays+=6, out+=4)
    {
        Hit hit;
        out[0]=-1.;
        out[1]=out[2]=out[3]=0.;
        if (grid.trace({rays[0],rays[1],rays[2]}, {rays[3],rays[4],rays[5]}, hit))
        {
            out[0]=hit.t;
            out[1+hit.axis]=hit.sign;
        }
    }
}

POPLAR_API void poplarRender(const uint8_t* volume, int n, int width, int spp, uint32_t seed,
                             double degrees, const double* lighting, int threads, float* out)
{
    const Grid grid{volume,n};
    const Vec albedo{lighting[0],lighting[1],lighting[2]};
    const Vec sun=unit({lighting[3],lighting[4],lighting[5]});
    const double irradiance=lighting[6];
    const double angle=degrees*pi/180., s=std::sin(angle), c=std::cos(angle);
    const Vec eye{n*(.5+4.*s),n*.5,n*(.5+4.*c)};
    const double span=24./72.;
    #pragma omp parallel for schedule(dynamic,16) num_threads(threads)
    for (int pixel=0; pixel<width*width; ++pixel)
    {
        double sum[8]{};
        for (int frame=0; frame<spp; ++frame)
        {
            uint32_t key=hash32(pixel^hash32(seed+frame+0x85ebca6bu));
            double x=((pixel%width+.5+tent(key))/width-.5)*span;
            double y=(.5-(pixel/width+.5+tent(key+1))/width)*span;
            Vec o=eye, d=unit({c*x-s,y,-s*x-c});
            Vec weight{1.,1.,1.};
            for (uint32_t bounce=0; bounce<=20; ++bounce)
            {
                Hit hit;
                if (!grid.trace(o,d,hit)) break;
                if (bounce==0)
                {
                    sum[0]+=1.;
                    sum[1]+=hit.t/n;
                    sum[2+hit.axis]+=hit.sign;
                }
                for (int i=0; i<3; ++i)
                {
                    o[i]+=hit.t*d[i];
                    weight[i]*=albedo[i];
                }
                // Outgoing rays start in air. Snap the hit coordinate to the
                // integer face before offsetting by a tiny fraction of a voxel.
                o[hit.axis]=std::round(o[hit.axis])+hit.sign*1.e-8;
                double cosine=hit.sign*sun[hit.axis];
                Hit blocker;
                if (cosine>0. && !grid.trace(o,sun,blocker))
                    for (int i=0; i<3; ++i) sum[5+i]+=weight[i]*(irradiance*cosine/pi);
                if (bounce==20) break;
                uint32_t stream=hash32(key+0x9e3779b9u*(bounce+1));
                double survival=std::clamp(std::max({weight[0],weight[1],weight[2]}),.05,.95);
                if (uniform(stream+2)>=survival) break;
                for (int i=0; i<3; ++i) weight[i]/=survival;
                d=cosineDirection(hit,stream);
            }
        }
        for (int i=0; i<8; ++i) out[8*pixel+i]=float(sum[i]/spp);
    }
}
