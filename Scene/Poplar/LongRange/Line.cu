// Pathwise gradient of lineal-path probabilities on the actual finite lattice.
// One CUDA block shares a single pair of white-noise vectors for an entire
// segment. Independent segments always use independent vectors.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
constexpr int Threads = 128, Limit = 3072;

struct Ray { float3 o, d; float length, first; };
struct Node { float u, angle; float3 qs, ql; };
struct Point { float u, angle, qs, ql; };
struct Saved { float t, u, angle, qs, ql; };
struct Params {
    const Node* grid;
    const Ray* ray;
    const Node* bounds; // componentwise maxima followed by minima
    float* prob;
    Saved* saved;
    int cells;
    unsigned seed;
    float quadrature;
};
__device__ float dot3(float3 a,float3 b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 sq(float3 a) {return {a.x*a.x,a.y*a.y,a.z*a.z};}
__device__ float cdf(float u) {return .5f*erfcf(-.7071067811865475f*u);}
__device__ float pdf(float u) {return .3989422804014327f*expf(-.5f*u*u);}

struct Basis {
    int base, n;
    float x,y,z;
    __device__ Basis(int cells, const Ray& r, float t) {
        n=cells+1;
        float h=float(cells)/500.f;
        x=fminf(float(cells),fmaxf(0.f,(r.o.x+t*r.d.x)*h));
        y=fminf(float(cells),fmaxf(0.f,(r.o.y+t*r.d.y)*h));
        z=fminf(float(cells),fmaxf(0.f,(r.o.z+t*r.d.z)*h));
        int i=min(cells-1,int(x)),j=min(cells-1,int(y)),k=min(cells-1,int(z));
        base=i+n*(j+n*k);
        x-=i; y-=j; z-=k;
    }
    __device__ int offset(int i) const {return base+(i&1)+n*(((i>>1)&1)+n*(i>>2));}
    __device__ float weight(int i) const {return (i&1?x:1-x)*(i&2?y:1-y)*(i&4?z:1-z);}
    template<bool dual>
    __device__ Point eval(const Node* grid,float3 d2) const {
        Point q={};
        #pragma unroll
        for(int i=0;i<8;i++) {
            Node v=grid[offset(i)];
            float f=weight(i);
            q.u+=f*v.u;
            q.qs+=f*dot3(d2,v.qs);
            if(dual){q.angle+=f*v.angle; q.ql+=f*dot3(d2,v.ql);}
        }
        return q;
    }
    template<bool dual>
    __device__ void scatter(Node* grad,float3 d2,float scale,Saved a) const {
        if(scale==0) return;
        for(int i=0;i<8;i++) {
            Node* g=grad+offset(i);
            float f=weight(i)*scale;
            if(f==0.f) continue;
            atomicAdd(&g->u,f*a.u);
            atomicAdd(&g->qs.x,f*d2.x*a.qs);
            atomicAdd(&g->qs.y,f*d2.y*a.qs);
            atomicAdd(&g->qs.z,f*d2.z*a.qs);
            if(dual) {
                atomicAdd(&g->angle,f*a.angle);
                atomicAdd(&g->ql.x,f*d2.x*a.ql);
                atomicAdd(&g->ql.y,f*d2.y*a.ql);
                atomicAdd(&g->ql.z,f*d2.z*a.ql);
            }
        }
    }
};

// Two independent coordinates, each used with its antithetic reflection.
__device__ float2 white(unsigned seed,unsigned ray,unsigned index) {
    uint64_t v = (uint64_t(seed)<<32) ^ ((uint64_t(ray)<<12)+index);
    v+=0x9e3779b97f4a7c15ull;
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
    v=(v^(v>>27))*0x94d049bb133111ebull;
    v^=v>>31;
    float a=6.28318530718f*((float(unsigned(v)>>9)+.5f)*0x1p-23f);
    float r=sqrtf(-2.f*logf((float(v>>41)+.5f)*0x1p-23f));
    float s,c;
    sincosf(a,&s,&c);
    return {r*s,r*c};
}
struct Source {
    float spacing, e;
    int pad, count;
    __device__ void setup(float qmax,float qmin,float length,float share) {
        spacing=.5f*.999f*rsqrtf(qmax);
        pad=int(ceilf(3.f*rsqrtf(qmin)/spacing))+1;
        count=int(ceilf(length/spacing))+2*pad+1;
        e=share*rsqrtf(float(count));
    }
};

struct Noise { float2 value, dq; float b, db; };
template<bool withDerivative>
__device__ Noise filter(const float2* w,Source src,float t,float q) {
    float invEll=sqrtf(q), sigma=.893243842f*sqrtf(src.spacing*invEll);
    float d=src.spacing*invEll, f=t/src.spacing;
    int begin=int(ceilf(f-3.f/d)), end=int(f+3.f/d);
    Noise a={};
    for(int i=begin;i<=end;i++){
        float x=(f-float(i))*d;
        float v=__saturatef(2.f*(3.f-fabsf(x)));
        float g=sigma*__expf(-x*x), weight=g*v*v*(3.f-2.f*v);
        float2 z=w[i+src.pad];
        a.value.x+=weight*z.x;
        a.value.y+=weight*z.y;
        a.b+=weight;
        if(withDerivative) {
            // d/dq of the normalized Gaussian including the radius taper.
            float dw=((.25f-x*x)*weight-6.f*g*fabsf(x)*v*(1.f-v))/q;
            a.dq.x+=dw*z.x;
            a.dq.y+=dw*z.y;
            a.db+=dw;
        }
    }
    a.b*=src.e;
    a.db*=src.e;
    return a;
}

__device__ float lane(float2 x,int k){
    return (k&1?-1.f:1.f)*(k<2?x.x:x.y);
}

struct Minimum {
    float v,t;
    __device__ void insert(float x,float s) {
        if (x<v) {v=x; t=s;}
    }
    __device__ void reduce() {
        for(int j=16;j>0;j/=2)
            insert(__shfl_down_sync(0xffffffff,v,j),__shfl_down_sync(0xffffffff,t,j));
    }
};

template<int mode>
__global__ void predict(Params p) {
    constexpr bool dual=mode!=1;
    constexpr bool four=mode==5;
    const int tid=threadIdx.x, id=blockIdx.x;
    const int n1=p.cells+1, volume=n1*n1*n1;
    Ray ray=p.ray[id];
    float3 d2=sq(ray.d);
    Source a={},b={},c={},d={};
    // For positive lobes project out a DC mode common to both scales.
    // With a signed long lobe the short DC mode alone is strictly positive.
    float share=four?.5f:(mode==2?.7071067811865475f:1.f);
    a.setup(dot3(d2,p.bounds[0].qs),dot3(d2,p.bounds[1].qs),ray.length,share);
    if(dual) b.setup(dot3(d2,p.bounds[0].ql),dot3(d2,p.bounds[1].ql),
                    ray.length,(mode==2 || four)?share:0.f);
    if(four) {
        c.setup(dot3(d2,p.bounds[2].qs),dot3(d2,p.bounds[3].qs),ray.length,share);
        d.setup(dot3(d2,p.bounds[2].ql),dot3(d2,p.bounds[3].ql),ray.length,share);
    }
    int length=a.count+b.count+c.count+d.count;
    if (length>Limit) {
        if(tid<4) p.prob[4*id+tid]=nanf("");
        // A failed flight must not expose uninitialized hit data to autograd.
        // The host deliberately checks losses in batches rather than forcing
        // a device synchronization after every kernel launch.
        constexpr int slots = four ? 8 : 4;
        if(p.saved && tid<slots) p.saved[slots*id+tid]={};
        return;
    }
    __shared__ float2 w[Limit], sum[Threads];
    float2 z={};
    for(int i=tid;i<length;i+=Threads) {
        float2 g=white(p.seed,id,i);
        w[i]=g;
        float e=i<a.count?a.e:b.e;
        if(four && i>=a.count+b.count) e=i<a.count+b.count+c.count?c.e:d.e;
        z.x+=g.x*e;
        z.y+=g.y*e;
    }
    sum[tid]=z;
    __syncthreads();
    for(int k=Threads/2;k>0;k/=2) {
        if(tid<k) {
            sum[tid].x+=sum[tid+k].x;
            sum[tid].y+=sum[tid+k].y;
        }
        __syncthreads();
    }
    float step=fminf(a.spacing,200.f/p.cells)*p.quadrature;
    int n=int(ceilf(ray.length/step));
    Minimum best[4];
    #pragma unroll
    for(int k=0;k<4;k++) best[k]={1.e30f,0.f};
    for(int j=tid;j<=n;j+=Threads) {
        float t=(j==n)?ray.length:ray.length*float(j)/float(n);
        Point q=Basis(p.cells,ray,t).eval<dual>(p.grid,d2);
        Noise x=filter<false>(w,a,t,q.qs), y={};
        float sn=0,cs=1;
        if(dual){sincosf(q.angle,&sn,&cs);y=filter<false>(w+a.count,b,t,q.ql);}
        // Fold after interpolation. This keeps each local power and every
        // same-sign pair fixed, changing only opposite-sign long covariances.
        if(mode==4) sn=fabsf(sn);
        if(four) {
            // Three spherical angles parameterize four nonnegative weights
            // with unit squared norm. The second volume stores alpha, beta.
            Point o=Basis(p.cells,ray,t).eval<true>(p.grid+volume,d2);
            Noise h=filter<false>(w+a.count+b.count,c,t,o.qs);
            Noise j4=filter<false>(w+a.count+b.count+c.count,d,t,o.ql);
            float sa,ca,sb,cb;
            sincosf(o.u,&sa,&ca);
            sincosf(o.angle,&sb,&cb);
            float den=cs*(ca*x.b+sa*y.b)+sn*(cb*h.b+sb*j4.b);
            #pragma unroll
            for(int k=0;k<4;k++) {
                float first=ca*lane(x.value,k)+sa*lane(y.value,k);
                float last=cb*lane(h.value,k)+sb*lane(j4.value,k);
                best[k].insert((q.u+cs*first+sn*last)/den,t);
            }
            continue;
        }
        float inv=1.f/(cs*x.b+sn*y.b);
        #pragma unroll
        for(int k=0;k<4;k++)
            best[k].insert((q.u+cs*lane(x.value,k)+sn*lane(y.value,k))*inv,t);
    }
    __shared__ Minimum tmp[4][Threads/32];
    #pragma unroll
    for(int k=0;k<4;k++) {
        best[k].reduce();
        if(tid%32==0) tmp[k][tid/32]=best[k];
    }
    __syncthreads();
    if(tid>=4) return;
    Minimum hit=tmp[tid][0];
    for(int j=1;j<Threads/32;j++) hit.insert(tmp[tid][j].v,tmp[tid][j].t);
    float r=hit.v-lane(sum[0],tid);
    p.prob[4*id+tid]=cdf(r);
    if(!p.saved) return;

    // Differentiate the active threshold. Its location and lattice spacing
    // are fixed for this update. Ties have zero probability for generic paths.
    Point q=Basis(p.cells,ray,hit.t).eval<dual>(p.grid,d2);
    Noise x=filter<true>(w,a,hit.t,q.qs), y={};
    float sn=0.f,cs=1.f;
    if(dual){sincosf(q.angle,&sn,&cs);y=filter<true>(w+a.count,b,hit.t,q.ql);}
    if(mode==4) sn=fabsf(sn);
    if(four) {
        Point o=Basis(p.cells,ray,hit.t).eval<true>(p.grid+volume,d2);
        Noise h=filter<true>(w+a.count+b.count,c,hit.t,o.qs);
        Noise j4=filter<true>(w+a.count+b.count+c.count,d,hit.t,o.ql);
        float sa,ca,sb,cb;
        sincosf(o.u,&sa,&ca);
        sincosf(o.angle,&sb,&cb);
        float g=pdf(r)/(cs*(ca*x.b+sa*y.b)+sn*(cb*h.b+sb*j4.b));
        float f0=lane(x.value,tid)-hit.v*x.b, f1=lane(y.value,tid)-hit.v*y.b;
        float f2=lane(h.value,tid)-hit.v*h.b, f3=lane(j4.value,tid)-hit.v*j4.b;
        p.saved[8*id+2*tid]={hit.t,g,g*(cs*(cb*f2+sb*f3)-sn*(ca*f0+sa*f1)),
            g*cs*ca*(lane(x.dq,tid)-hit.v*x.db),g*cs*sa*(lane(y.dq,tid)-hit.v*y.db)};
        p.saved[8*id+2*tid+1]={hit.t,g*cs*(ca*f1-sa*f0),g*sn*(cb*f3-sb*f2),
            g*sn*cb*(lane(h.dq,tid)-hit.v*h.db),g*sn*sb*(lane(j4.dq,tid)-hit.v*j4.db)};
        return;
    }
    float g=pdf(r)/(cs*x.b+sn*y.b);
    Saved s={hit.t,g,
        g*(cs*(lane(y.value,tid)-hit.v*y.b)-sn*(lane(x.value,tid)-hit.v*x.b)),
        g*cs*(lane(x.dq,tid)-hit.v*x.db),g*sn*(lane(y.dq,tid)-hit.v*y.db)};
    if(mode==4 && q.angle<0.f) s.angle=-s.angle;
    p.saved[4*id+tid]=s;
}

template<bool dual,bool four=false>
__global__ void backward(Node* grad,const Ray* rays,const Saved* saved,
                         const float* upstream,int cells,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*count) return;
    Ray r=rays[i/4];
    Saved s=saved[four?2*i:i];
    Basis(cells,r,s.t).scatter<dual>(grad,sq(r.d),upstream[i],s);
    if(four) {
        int n=cells+1;
        Basis(cells,r,s.t).scatter<true>(grad+n*n*n,sq(r.d),upstream[i],saved[2*i+1]);
    }
}

// Stationary-gradient Rice hazard applied locally, integrated in both
// directions with endpoint caps. The odd part is an exact boundary term.
// Each interval uses a midpoint and the directional secant of the mean.
template<bool adjoint>
__global__ void macro(Params p,const float* upstream, Node* grad) {
    int tid=threadIdx.x,id=blockIdx.x;
    Ray r=p.ray[id];
    float3 d2=sq(r.d);
    int n=int(ceilf(r.length*p.cells/(100.f*p.quadrature)));
    float dt=r.length/max(1,n), s=0.f;
    float g=0.f;
    if(adjoint) g=p.prob[4*id]*(upstream[4*id]+upstream[4*id+1]+upstream[4*id+2]+upstream[4*id+3]);
    for(int j=tid;j<n;j+=Threads) {
        Basis a(p.cells,r,dt*j),b(p.cells,r,dt*(j+1));
        Point x=a.eval<false>(p.grid,d2),y=b.eval<false>(p.grid,d2);
        float u=.5f*(x.u+y.u), q=.5f*(x.qs+y.qs);
        float width=dt*sqrtf(q), v=(y.u-x.u)/width, h=pdf(u)/cdf(u);
        float odd=cdf(v)-.5f, phi=pdf(v);
        float cost=h*width*(phi+v*odd);
        if(adjoint) {
            float du=.5f*cost*(u+h), dq=-.25f*h*width*phi/q;
            a.scatter<false>(grad,d2,g,{0.f,du+h*odd,0.f,dq,0.f});
            b.scatter<false>(grad,d2,g,{0.f,du-h*odd,0.f,dq,0.f});
        } else s-=cost;
    }
    if(tid<2) {
        Basis a(p.cells,r,tid?r.length:0.f);
        float u=a.eval<false>(p.grid,d2).u;
        if(adjoint) a.scatter<false>(grad,d2,g,{0.f,.5f*pdf(u)/cdf(u),0.f,0.f,0.f});
        else s+=.5f*logf(cdf(u));
    }
    if(!adjoint) {
        __shared__ float sums[Threads];
        sums[tid]=s;
        __syncthreads();
        for(int k=Threads/2;k>0;k/=2) {
            if(tid<k) sums[tid]+=sums[tid+k];
            __syncthreads();
        }
        if(tid<4) p.prob[4*id+tid]=expf(sums[0]);
    }
}
}

API int lineGP(const Node* grid,const Ray* rays,const Node* bounds,
               float* prob,Saved* saved,int cells,int count,unsigned seed,int mode,
               float quadrature, const float* upstream,Node* grad,cudaStream_t stream) {
    Params p={grid,rays,bounds,prob,saved,cells,seed,quadrature};
    if(mode==0) {
        if(grad) macro<true><<<count,Threads,0,stream>>>(p,upstream,grad);
        else macro<false><<<count,Threads,0,stream>>>(p,nullptr,nullptr);
    } else if(grad) {
        int n=(4*count+Threads-1)/Threads;
        if(mode==1) backward<false><<<n,Threads,0,stream>>>(grad,rays,saved,upstream,cells,count);
        else if(mode==5) backward<true,true><<<n,Threads,0,stream>>>(grad,rays,saved,upstream,cells,count);
        else backward<true><<<n,Threads,0,stream>>>(grad,rays,saved,upstream,cells,count);
    } else {
        if(mode==1) predict<1><<<count,Threads,0,stream>>>(p);
        else if(mode==2) predict<2><<<count,Threads,0,stream>>>(p);
        else if(mode==3) predict<3><<<count,Threads,0,stream>>>(p);
        else if(mode==4) predict<4><<<count,Threads,0,stream>>>(p);
        else predict<5><<<count,Threads,0,stream>>>(p);
    }
    return int(cudaGetLastError());
}
