#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include "CubicDowncrossing.hpp"

namespace fcc {
namespace roots = Tungsten::CubicDowncrossing;
using Cubic = roots::Cubic;
struct Vec { double x,y,z; };
inline Vec operator+(Vec a, Vec b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline Vec operator-(Vec a, Vec b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
inline Vec operator*(Vec a, double b) { return {a.x*b,a.y*b,a.z*b}; }
inline double dot(Vec a,Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline double length(Vec v) { return std::sqrt(dot(v,v)); }
struct Index { int x,y,z; };
inline Index operator+(Index a,Index b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
inline Index operator*(Index a,int s) { return {a.x*s,a.y*s,a.z*s}; }
inline Vec pos(Index i) { return {double(i.x),double(i.y),double(i.z)}; }
inline Index cell(Vec x) { return {int(std::floor(x.x)),int(std::floor(x.y)),int(std::floor(x.z))}; }
struct Jet { double f; Vec grad; };
inline Jet operator+(Jet a,Jet b) { return {a.f+b.f,a.grad+b.grad}; }

#include "tables.inc"

// The same world site always replays the same normal, regardless of the
// direction, query order or lifetime of the ray-local caches.
inline uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline double normal(Index j,uint64_t seed) {
    auto key = mix((uint64_t(uint32_t(j.x)) << 32) | uint32_t(j.y));
    auto b = mix(key ^ mix(0xd1b54a32d192ed03ULL + seed + uint32_t(j.z)*0x9e3779b97f4a7c15ULL));
    double u = (uint32_t(b)+0.5) * 0x1p-32;
    double v = ((b>>32)+0.5) * 0x1p-32;
    return std::sqrt(-2.*std::log(u))*std::cos(6.283185307179586*v);
}
struct Stats { uint64_t pieces=0, stencils=0, coefficients=0, gaussians=0; };
template<int N> struct Cache {
    struct Slot { Index j; double value; };
    Slot slots[N*N*N];
    // Only one realization per cache. The tag checks all coordinates.
    Cache() { for(auto& e: slots) e.j.x=std::numeric_limits<int>::min(); }
    template<class Fn> double get(Index j, Fn fn) {
        auto& e = slots[((j.x & (N-1))*N+(j.y & (N-1)))*N+(j.z & (N-1))];
        if (e.j.x!=j.x || e.j.y!=j.y || e.j.z!=j.z) e={j,fn()};
        return e.value;
    }
};

struct Field {
    uint64_t seed;
    double pitch, b, amplitude;
    Field(uint64_t seed, double pitch, double b, double sigma=1.)
        : seed(seed),pitch(pitch),b(b),
          amplitude(sigma*std::sqrt(140./(29.+183.*b+774.*b*b))) {}
};

template<bool reuse> struct Window {
    const Field field;
    Stats& stats;
    Cache<4> nodes;
    Cache<8> sources;
    Window(Field f, Stats& s) : field(f),stats(s) {}
    double gaussian(Index j) {
        auto make=[&] { ++stats.gaussians; return normal(j, field.seed); };
        if constexpr(reuse) return sources.get(j,make);
        else return make();
    }
    double coeff(Index j) {
        constexpr Index neighbors[] = {
            {1,1,0},{1,-1,0},{-1,1,0},{-1,-1,0},
            {1,0,1},{1,0,-1},{-1,0,1},{-1,0,-1},
            {0,1,1},{0,1,-1},{0,-1,1},{0,-1,-1}
        };
        auto make=[&] {
            ++stats.coefficients;
            double sum=0.;
            if(field.b!=0.) for(auto d: neighbors) sum+=gaussian(j+d);
            return field.amplitude*(gaussian(j)+field.b*sum);
        };
        if constexpr(reuse) return nodes.get(j,make);
        else return make();
    }
};

// Total-degree cubic in x,y,z, in lexicographic order of exponents.
struct Piece {
    Vec anchor;
    double scale;
    double p[20];
    template<bool reuse> Piece(Vec world,Window<reuse>& window) {
        const auto q=world*(1./window.field.pitch);
        auto base=cell(q);
        const int odd=(base.x+base.y+base.z)&1;
        const int sign=1-2*odd;
        base=base+Index{odd,odd,odd};
        anchor=pos(base)*window.field.pitch;
        scale=sign/window.field.pitch;
        auto u=(q-pos(base))*sign;
        int k=0;
        if (u.x+u.y+u.z<1) k=1;
        else if (-u.x+u.y+u.z>1) k=2;
        else if (u.x-u.y+u.z>1) k=3;
        else if (u.x+u.y-u.z>1) k=4;
        double w[16];
        ++window.stats.stencils;
        for(int i=0;i<16;++i) w[i]=window.coeff(base+offsets[k][i]*sign);
        assemble(k,w,p);
    }
    Jet eval(Vec v) const {
        auto [x,y,z]=(v-anchor)*scale;
        double a=p[0]+z*(p[1]+z*(p[2]+z*p[3]))+y*(p[4]+z*(p[5]+z*p[6])+y*(p[7]+z*p[8]+y*p[9]));
        double b=p[10]+z*(p[11]+z*p[12])+y*(p[13]+z*p[14]+y*p[15]);
        double c=p[16]+z*p[17]+y*p[18];
        double dx=b+x*(2*c+3*x*p[19]);
        double dy=p[4]+z*(p[5]+z*p[6])+y*(2*(p[7]+z*p[8])+3*y*p[9])
                 +x*(p[13]+z*p[14]+2*y*p[15]+x*p[18]);
        double dz=p[1]+z*(2*p[2]+3*z*p[3])+y*(p[5]+2*z*p[6]+y*p[8])
                 +x*(p[11]+2*z*p[12]+y*p[14]+x*p[17]);
        return {a+x*(b+x*(c+x*p[19])),Vec{dx,dy,dz}*scale};
    }
};

// A ray crosses the Cartesian integer planes and four families of odd
// diagonal planes. Separate mean-grid cuts avoid differentiating across faces.
struct Ray { Vec o,d; double end; Vec at(double t) const { return o+d*t; } };
struct Cuts {
    double t[10], step[10];
    void init(int i,double x,double v) {
        if(v==0.) { t[i]=step[i]=std::numeric_limits<double>::infinity(); return; }
        t[i]=((v>0 ? std::floor(x)+1 : std::ceil(x)-1)-x)/v;
        step[i]=1/std::abs(v);
    }
    Cuts(Ray r,double h,double meanPitch) {
        constexpr Vec n[]={{1,0,0},{0,1,0},{0,0,1},{1,1,1},{-1,1,1},{1,-1,1},{1,1,-1}};
        for(int i=0;i<3;++i) {
            init(i,dot(n[i],r.o)/h,dot(n[i],r.d)/h);
            init(i+7,dot(n[i],r.o)/meanPitch,dot(n[i],r.d)/meanPitch);
        }
        for(int i=3;i<7;++i) init(i,(dot(n[i],r.o)/h-1)*.5,dot(n[i],r.d)/(2*h));
    }
    double next(int begin,int end,double limit) const {
        for(int i=begin;i<end;++i) limit=std::min(limit,t[i]);
        return limit;
    }
    void advance(double u) {
        for(int i=0;i<10;++i) if(t[i]<=u) t[i]+=step[i];
    }
};

// Mean::piece(midpoint) selects the correct one-sided trilinear polynomial.
// The span callback can terminate immediately at the first descending root.
template<bool reuse, class Mean, class Fn>
void walk(const Field& field, Ray r, const Mean& mean, Stats& stats, Fn span) {
    Window<reuse> window(field,stats);
    Cuts cuts(r,field.pitch,mean.pitch);
    double lo=0;
    while(lo<r.end) {
        const double end=cuts.next(0,7,r.end);
        Piece noise(r.at((lo+end)*.5),window);
        while(lo<end) {
            const double hi=cuts.next(7,10,end);
            const auto m=mean.piece(r.at((lo+hi)*.5));
            auto eval=[&](double t) { return noise.eval(r.at(t))+m.eval(r.at(t)); };
            const Jet l=eval(lo), h=eval(hi);
            const double a=dot(l.grad,r.d)*(hi-lo), b=dot(h.grad,r.d)*(hi-lo), delta=h.f-l.f;
            const Cubic c{l.f,a,3*delta-2*a-b,a+b-2*delta};
            ++stats.pieces;
            if (!span(lo,hi,c,eval)) return;
            cuts.advance(hi);
            lo=hi;
        }
    }
}
} // namespace fcc
