#pragma once
// Six-shrub study. One untransformed prototype, one compact lobe buffer.
// The raw buffer is the unquantized slice for the fixed central M1 view.
StructuredBuffer<float> jointData;
Texture3D<float4> jointBasis;
SamplerState jointSampler;

float3 jointDirection(uint id)
{
    uint j = 3*id;
    return float3(jointData[j],jointData[j+1],jointData[j+2]);
}

uint jointFold8(int2 xy)
{
    if(xy.x<0 || xy.x>7) xy.y=7-xy.y;
    xy.x=clamp(xy.x,0,7);
    if(xy.y<0 || xy.y>7) xy.x=7-xy.x;
    return uint(clamp(xy.y,0,7)*8+xy.x);
}

float jointRaw(uint base, float3 incident)
{
    if(jointLight>0) return jointData[base+63+jointLight];
    float2 p=8.f*saturate(ndir_to_oct_unorm(incident))-0.5f;
    int2 i=int2(floor(p));
    float2 t=frac(p);
    float a=lerp(jointData[base+jointFold8(i)],jointData[base+jointFold8(i+int2(1,0))],t.x);
    float b=lerp(jointData[base+jointFold8(i+int2(0,1))],jointData[base+jointFold8(i+int2(1,1))],t.x);
    return lerp(a,b,t.y);
}

float3 jointSurface(RayMarchingSurface surface, HitResult hit,float3 l,float3 v,float3 h)
{
    uint first=loadGBuffer(hit.payload).firstLobe;
    float denom=surface.frontWeightSum(v);
    if(denom<=0) return 0.f;
    uint count=uint(jointData[12]);
    // Evaluate internal visibility at the same view as the raw BVH probe.
    // Per-pixel v is retained for all BSDF, normal and camera calculations.
    float3 vc=jointDirection(0);
    float x=clamp(1.f-dot(l,vc),0.f,2.f);
    if(x<1.e-7f) x=0.f; // Eliminate numerical drift at the diagonal.
    float2 shape=1.f-exp(-float2(4.f,64.f)*x);
    float3 result=0;
    for(uint i=0;i<surface.lobeCount;i++)
    {
        float pw=surface.projectedWeight(i,v);
        float3 n=surface.lobes[i].n;
        if(pw<=0.f || dot(n,l)<=0.f) continue;
        uint k=first+i;
        float c=1.f;
        if(jointMode==1)
            c=jointRaw(32+count*2+k*67,l);
        else if(jointMode==2)
        {
            uint u=asuint(jointData[32+k]);
            c=saturate(1.f-dot(shape,float2(u&255u,(u>>8)&255u)/255.f));
        }
        else
        {
            uint u=asuint(jointData[32+count+k]);
            float4 q=float4(u&255u,(u>>8)&255u,(u>>16)&255u,(u>>24)&255u)/255.f;
            float4 coeff=float4(jointData[16],jointData[17],jointData[18],jointData[19])
                         +q*float4(jointData[20],jointData[21],jointData[22],jointData[23]);
            float3 xyz=saturate(float3(dot(n,l),dot(n,vc),sqrt(sqrt(0.5f*x))));
            float4 basis=jointBasis.SampleLevel(jointSampler,(31.f*xyz+.5f)/32.f,0);
            c=saturate(1.f-dot(coeff,basis));
        }
        result+=(pw/denom)*surface.lobes[i].eval(l,v,h)*c;
    }
    return result;
}
