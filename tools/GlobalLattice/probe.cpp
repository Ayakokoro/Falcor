#include "global.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace fcc;

// Reproducible trilinear mean with nonzero mixed term and slope jumps.
// Its voxel planes are deliberately misaligned with the noise partition.
struct Mean {
    double pitch=1.31;
    struct Cell {
        Vec a;
        double h,sign;
        Jet eval(Vec v) const {
            auto [x,y,z]=(v-a)*(2./h)-Vec{1,1,1};
            return {0.75+0.1*v.y+sign*x*y*z,Vec{0,.1,0}+Vec{y*z,x*z,x*y}*(2*sign/h)};
        }
    };
    Cell piece(Vec x) const {
        const auto j=cell(x*(1./pitch));
        return {pos(j)*pitch,pitch,((j.x+j.y+j.z)&1) ? -.18 : .18};
    }
};

struct Hit { double t=-1; Vec grad{}; };
template<bool reuse>
Hit trace(Field field, Ray r, Stats& stats) {
    Hit hit;
    bool positive=true;
    walk<reuse>(field,r,Mean{},stats,[&](double lo,double hi,const Cubic& c,auto eval){
        double u{};
        if (!roots::first(c,positive,u)) return true;
        hit.t=lo+u*(hi-lo);
        hit.grad=eval(hit.t).grad;
        return false;
    });
    return hit;
}

struct Error {
    double value=0,derivative=0,direction=0,gradient=0,root=0,face=0;
    uint64_t spans=0,hits=0;
};

void check(Field field,Ray r,int id,Error& err,std::ofstream& csv) {
    Stats s{};
    auto a=trace<true>(field,r,s), b=trace<false>(field,r,s);
    if(a.t!=b.t || length(a.grad-b.grad)!=0.) throw std::runtime_error("cache mismatch");
    const Mean mean;
    auto direct=[&](Vec x) {
        Window<false> w(field,s);
        return Piece(x,w).eval(x)+mean.piece(x).eval(x);
    };
    if(a.t>=0) {
        ++err.hits;
        Jet sample=direct(r.at(a.t));
        err.root=std::max(err.root,std::abs(sample.f));
        err.gradient=std::max(err.gradient,length(sample.grad-a.grad));
        if(dot(sample.grad,r.d)>1.e-7) throw std::runtime_error("wrong root orientation");
    }
    // Re-query independently at interior points. Reverse the segment and
    // also cross each point with a different direction in the same field.
    auto verify=[&](Ray segment, bool record) {
        Jet lastNoise{};
        walk<true>(field,segment,mean,s,[&](double lo,double hi,const Cubic& c,auto eval) {
            ++err.spans;
            if(record && csv.is_open()) csv<<id<<','<<lo<<','<<hi<<','<<c[0]<<','<<c[1]<<','<<c[2]<<','<<c[3]<<','<<a.t<<'\n';
            // Subtract one-sided mean gradients so their jumps do not enter
            // the continuity test for the FCC noise itself.
            auto m=mean.piece(segment.at((lo+hi)*.5));
            auto noise=[&](double t) {
                auto f=eval(t), mu=m.eval(segment.at(t));
                return Jet{f.f-mu.f,f.grad-mu.grad};
            };
            if(lo>0.) {
                Jet first=noise(lo);
                err.face=std::max({err.face,std::abs(lastNoise.f-first.f),length(lastNoise.grad-first.grad)});
            }
            lastNoise=noise(hi);
            if (hi-lo < 1.e-10) return true;
            for (double u : {.137,.503,.851}) {
                double t=lo+u*(hi-lo);
                auto x=segment.at(t);
                auto ref=direct(x);
                auto fromSegment=eval(t);
                err.value=std::max(err.value,std::abs(roots::value(c,u)-ref.f));
                err.derivative=std::max(err.derivative,
                    std::abs(roots::slope(c,u)-dot(ref.grad,segment.d)*(hi-lo)));
                err.gradient=std::max(err.gradient,length(fromSegment.grad-ref.grad));
                if (record && u==.503) {
                    Vec d{.36,-.48,.8};
                    Ray other{x-d*.19,d,.37};
                    walk<true>(field,other,mean,s,[&](double l,double h,const Cubic& p,auto jet) {
                        if(h<=.19) return true;
                        err.direction=std::max(err.direction,
                            std::abs(roots::value(p,(.19-l)/(h-l))-ref.f));
                        // Mean at a grid face has two one-sided gradients.
                        if(l<.19-1.e-10 && h>.19+1.e-10)
                            err.gradient=std::max(err.gradient,length(jet(.19).grad-ref.grad));
                        return false;
                    });
                }
            }
            return true;
        });
    };
    verify(r,true);
    verify({r.at(r.end),r.d*(-1.),r.end},false);
}

struct Bench { Stats stats{}; uint64_t hits=0; double sum=0, ms=0; };
template<bool reuse>
Bench run(Field f,const std::vector<Ray>& rays) {
    Bench b;
    auto start=std::chrono::steady_clock::now();
    for(auto r:rays) {
        Hit h=trace<reuse>(f,r,b.stats);
        if(h.t>=0) { b.sum+=h.t+dot(h.grad,r.d); ++b.hits; }
    }
    b.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return b;
}
void report(const char* key,const Bench& b) {
    const auto& s=b.stats;
    std::cout<<",\n  \""<<key<<"\": {\"ms\": "<<b.ms<<", \"hits\": "<<b.hits
             <<", \"pieces\": "<<s.pieces<<", \"fcc_spans\": "<<s.stencils
             <<", \"coefficients\": "<<s.coefficients<<", \"gaussian_draws\": "<<s.gaussians
             <<", \"checksum\": "<<b.sum<<"}";
}
int main(int argc,char** argv) {
    std::ofstream csv;
    if(argc>1) {
        csv.open(argv[1]);
        if(!csv) return 2;
        csv<<std::setprecision(17)<<"id,lo,hi,c0,c1,c2,c3,hit\n";
    }
    const Field f(731451, .68,.72);
    std::mt19937_64 gen(72);
    std::uniform_real_distribution<double> u(-1.,1.);
    std::vector<Ray> rays;
    for(int i=0;i<4096;++i) {
        Vec o{u(gen)*6,u(gen)*6,u(gen)*6}, d{u(gen),u(gen),u(gen)};
        rays.push_back({o,d*(1./length(d)),12.});
    }
    Error e{};
    for(int i=0;i<256;++i) check(Field(f.seed+i,f.pitch,f.b),rays[i],i,e,csv);
    int id=256;
    for(Vec d: {Vec{1,0,0},Vec{-1,0,0},Vec{0,0,1},Vec{1,1,1},Vec{-1,1,0},Vec{1,1.e-12,-1}}) {
        check(f,{{0,0,0},d*(1./length(d)),12.},id++,e,csv);
    }
    if(!e.hits || !(e.value<1.e-8 && e.derivative<1.e-8 && e.direction<1.e-8 &&
                    e.gradient<1.e-7 && e.root<1.e-7 && e.face<1.e-8)) {
        std::cerr<<"errors "<<e.value<<" "<<e.derivative<<" "<<e.direction<<" "<<e.gradient<<" "<<e.root<<" "<<e.face<<"\n";
        return 3;
    }
    std::vector<Bench> cached,plain;
    for(int k=0;k<6;++k) {
        if(k%2==0) cached.push_back(run<true>(f,rays));
        plain.push_back(run<false>(f,rays));
        if(k%2==1) cached.push_back(run<true>(f,rays));
        if(plain.back().hits!=cached.back().hits || plain.back().sum!=cached.back().sum) return 4;
    }
    auto median=[](std::vector<Bench>& b) {
        std::sort(b.begin()+1,b.end(),[](Bench a,Bench c){return a.ms<c.ms;});
        return b[3];
    };
    std::cout<<std::setprecision(13)<<"{\n  \"test_rays\": "<<id<<", \"test_spans\": "<<e.spans
             <<", \"test_hits\": "<<e.hits<<",\n  \"max_value_error\": "<<e.value
             <<", \"max_local_derivative_error\": "<<e.derivative
             <<",\n  \"max_cross_ray_error\": "<<e.direction
             <<", \"max_gradient_error\": "<<e.gradient
             <<", \"max_root_residual\": "<<e.root<<", \"max_noise_face_jump\": "<<e.face
             <<",\n  \"timing_rays\": "<<rays.size();
    report("no_reuse",median(plain));
    report("reuse",median(cached));
    std::cout<<"\n}\n";
}
