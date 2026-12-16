/*
 * Independent transmittance reference for the stationary Iris field.
 * No Falcor or Lattice code. Generate a continuous SE sample on each ray
 * with the power series of exp(u v). Integrate its constant coefficient
 * analytically. The DDA uses the quantized field from the renderer.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Vec = array<double, 3>;

Vec add(Vec p, Vec d, double t)
{
    return {p[0]+d[0]*t, p[1]+d[1]*t, p[2]+d[2]*t};
}
double norm(Vec v) { return sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]); }
Vec unit(Vec v) { return add({}, v, 1./norm(v)); }
Vec cross(Vec a, Vec b) { return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}; }
double mix(double a, double b, double t) { return a+t*(b-a); }

struct Grid
{
    int n[3];
    double step, ell;
    Vec origin;
    vector<float> mean;

    // Local trilinear interpolant and derivative along the unnormalized
    // interval vector. Use the same polynomial on both ends of a DDA piece.
    array<double, 2> jet(const float* v, Vec p, Vec d) const
    {
        double x=p[0], y=p[1], z=p[2];
        const int nx=n[0], stride=nx*n[1];
        const float* w = v+stride;
        double a=mix(v[0], v[1], x), b=mix(v[nx], v[nx+1], x);
        double c=mix(w[0], w[1], x), e=mix(w[nx], w[nx+1], x);
        double dx=mix(mix(double(v[1])-v[0], double(v[nx+1])-v[nx], y),
                      mix(double(w[1])-w[0], double(w[nx+1])-w[nx], y), z);
        double lo=mix(a,b,y), hi=mix(c,e,y);
        return {mix(lo,hi,z), d[0]*dx+d[1]*mix(b-a,e-c,z)+d[2]*(hi-lo)};
    }
};

// In |u| < 1.4, E sup |omitted terms| <= sqrt(2/pi) sum_{j>order} 1.4^j/sqrt(j!).
constexpr int order=30;
constexpr double tolerance=1.e-5;
struct Sample
{
    double c[order+1], d2;
    double series(double u) const
    {
        double p=c[order];
        for (int k=order-1; k>=1; --k) p=p*u+c[k];
        return u*p;
    }

    // Find the min of m(s)*exp(u(s)^2/2)+Q(u(s)), s in [0,1].
    // On an interval of width w the error from linear interpolation
    // at fraction v is bounded by K*w*w*v*(1-v)/2 for |f''|<=K.
    struct Piece
    {
        double a,b,c,d,u,du,K;
        const Sample& sample;
        double value(double s) const
        {
            double x=u+du*s;
            return (((d*s+c)*s+b)*s+a)*exp(.5*x*x)+sample.series(x);
        }
        void refine(double s, double t, double l, double r, double& best) const
        {
            double w=t-s, e=.5*K*w*w;
            if (min(l,r)-.25*e >= best-tolerance || abs(l-r)>=e) return;
            double mid=.5*(s+t), v=value(mid);
            best=min(best,v);
            refine(s,mid,l,v,best);
            refine(mid,t,v,r,best);
        }
    };

    double solve(const Grid& g, Vec p, Vec dir) const
    {
        // Parameter t is the signed z displacement from the centre in voxel units.
        double a=-.5*(g.n[2]-1), b=-a, scale=norm(dir)*g.step/g.ell;
        for (int i=0; i<2; ++i)
        {
            if (dir[i]==0.)
            {
                if (p[i]<0. || p[i]>g.n[i]-1) return 10.;
                continue;
            }
            double l=-p[i]/dir[i], r=(g.n[i]-1.-p[i])/dir[i];
            a=max(a,min(l,r));
            b=min(b,max(l,r));
        }
        if (b<=a) return 10.;
        if (max(abs(a),abs(b))*scale>=1.4) throw runtime_error("Outside the reference field range");
        int cell[3], step[3];
        Vec next;
        for (int i=0; i<3; ++i)
        {
            double x=p[i]+a*dir[i];
            step[i]=dir[i]<0. ? -1 : 1;
            cell[i]=clamp(int(dir[i]<0. ? ceil(x)-1 : floor(x)),0,g.n[i]-2);
            next[i]=dir[i]==0. ? b : (cell[i]+max(0,step[i])-p[i])/dir[i];
        }
        double best=1.e30, left=0.;
        bool first=true;
        while (a<b)
        {
            double end=min(b,min(next[0],min(next[1],next[2])));
            if (end>a)
            {
                double width=end-a, u=a*scale, du=width*scale;
                Vec local, delta;
                for (int i=0; i<3; ++i)
                {
                    local[i]=p[i]+a*dir[i]-cell[i];
                    delta[i]=dir[i]*width;
                }
                auto v=&g.mean[cell[0]+g.n[0]*(cell[1]+g.n[1]*cell[2])];
                auto l=g.jet(v,local,delta), r=g.jet(v,add(local,delta,1.),delta);
                double diff=r[0]-l[0], c=3.*diff-2.*l[1]-r[1], d=l[1]+r[1]-2.*diff;
                double m1=max({abs(l[1]),abs(r[1]),abs(3.*diff-l[1]-r[1])});
                double m2=max(abs(2.*c),abs(2.*c+6.*d));
                double x=max(abs(u),abs(end*scale));
                double k=exp(.5*x*x)*(m2+2.*x*du*m1+8.01*(1.+x*x)*du*du)+d2*du*du;
                Piece piece{l[0],l[1],c,d,u,du,k,*this};
                if (first) left=piece.value(0.);
                first=false;
                double right=piece.value(1.);
                best=min(best,min(left,right));
                piece.refine(0.,1.,left,right,best);
                left=right;
                a=end;
            }
            if (a>=b) break;
            for (int i=0; i<3; ++i)
            {
                if (next[i]>a) continue;
                cell[i]+=step[i];
                if (cell[i]<0 || cell[i]>=g.n[i]-1) return best;
                next[i]=(cell[i]+max(0,step[i])-p[i])/dir[i];
            }
        }
        return best;
    }
};

int main(int argc, char** argv)
{
    if (argc!=5) throw runtime_error("usage: IrisReference input.bin output.bin size spp");
    int size=stoi(argv[3]), spp=stoi(argv[4]);
    if (size<1 || spp<2) throw runtime_error("Invalid resolution or sample count");
    Grid g;
    ifstream f(argv[1], ios::binary);
    f.read((char*)g.n,sizeof(g.n));
    f.read((char*)&g.step,sizeof(double));
    f.read((char*)&g.ell,sizeof(double));
    f.read((char*)g.origin.data(),sizeof(Vec));
    if (!f || g.n[0]!=293 || g.n[1]!=293 || g.n[2]!=65 || g.step<=0 || g.ell<=0)
        throw runtime_error("Expected the 16-layer Iris field");
    g.mean.resize(size_t(g.n[0])*g.n[1]*g.n[2]);
    f.read((char*)g.mean.data(),g.mean.size()*sizeof(float));
    if (!f || !all_of(g.mean.begin(),g.mean.end(),[](float x){return abs(x)<=8.01f;}))
        throw runtime_error("Invalid normalized mean or invalid derivative bound");

    Vec eye={1.95,2.38,5.6}, w=unit({-1.95,1.01-2.38,-5.6});
    Vec u=unit(cross(w,{0.,1.,0.})), v=unit(cross(u,w));
    double factor[order+1]={1.};
    for (int k=1;k<=order;++k) factor[k]=factor[k-1]/sqrt(k);
    vector<array<float,4>> image(size_t(size)*size);
    #pragma omp parallel for schedule(dynamic,1)
    for (int y=0; y<size; ++y)
    {
        mt19937_64 engine(731032547u+uint32_t(y));
        normal_distribution<double> normal;
        uniform_real_distribution<double> uni;
        auto jitter=[&] {
            double r=uni(engine);
            return r<.5 ? sqrt(2.*r)-1. : 1.-sqrt(2.*(1.-r));
        };
        for (int x=0;x<size;++x)
        {
            double sum=0., sum2=0., plain=0., half=0.;
            for (int j=0;j<spp;++j)
            {
                double fx=((x+.5+jitter())*2./size-1.)*18./92.;
                double fy=(1.-(y+.5+jitter())*2./size)*18./92.;
                Vec dir=add(add(w,u,fx),v,fy);
                dir=add({},dir,1./dir[2]);
                Vec p=add(eye,dir,-eye[2]);
                for (int i=0; i<3; ++i) p[i]=(p[i]-g.origin[i])/g.step;
                p[2]=(g.n[2]-1)*.5;
                Sample z;
                z.d2=0.;
                for (int k=order;k>=1;--k)
                {
                    z.c[k]=factor[k]*normal(engine);
                    if (k>=2) z.d2=z.d2*1.4+abs(z.c[k])*k*(k-1);
                }
                double threshold=z.solve(g,p,dir);
                double tr=.5*erfc(-threshold/sqrt(2.));
                sum+=tr;
                sum2+=tr*tr;
                plain+=normal(engine)>-threshold;
                if (j<spp/2) half+=tr;
            }
            image[size_t(y)*size+x]={float(sum/spp),float(sum2/spp),float(plain/spp),float(half/(spp/2))};
        }
    }
    ofstream out(argv[2],ios::binary);
    out.write((char*)image.data(),image.size()*sizeof(image[0]));
    if (!out) throw runtime_error("Could not write reference");
}
