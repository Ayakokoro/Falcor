// Arbitrary views. Projected joint mass and visible mass are interpolated
// separately. The single-grid tests have three extra exact light columns.
float transferRaw(uint base, float3 incident, float3 view)
{
    float2 p=8.f*saturate(ndir_to_oct_unorm(view))-0.5f;
    int2 i=int2(floor(p));
    float2 t=frac(p);
    uint4 ids=uint4(jointFold8(i),jointFold8(i+int2(1,0)),jointFold8(i+int2(0,1)),jointFold8(i+1));
    float4 weights=float4((1-t.x)*(1-t.y),t.x*(1-t.y),(1-t.x)*t.y,t.x*t.y);
    float a=0.f,b=0.f;
    [unroll] for(uint j=0;j<4;j++)
    {
        if(jointLight==0)
        {
            uint row=base+ids[j]*64;
            a+=weights[j]*jointRaw(row,incident);
            b+=weights[j]*jointData[row+ids[j]];
        }
        else
        {
            a+=weights[j]*jointData[base+jointLight*64+ids[j]];
            b+=weights[j]*jointData[base+ids[j]];
        }
    }
    return b>1e-12f ? saturate(a/b):1.f;
}
