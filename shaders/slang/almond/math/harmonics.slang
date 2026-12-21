import almond.math.types;

namespace almond
{
    // One contiguous FP32 array per channel, degree L includes modes 0...(L+1)^2-1.
    public struct RealSH
    {
        public float values[16];
    }

    [Differentiable]
    float4 shTerms0(float3 v)
    {
        float x=v.x,y=v.y,z=v.z;
        return float4(0.28209479177387814347f,
                      -0.48860251190291992159f*y,
                      0.48860251190291992159f*z,
                      -0.48860251190291992159f*x);
    }

    [Differentiable]
    float4 shTerms1(float3 v)
    {
        float x=v.x,y=v.y,z=v.z;
        return float4(1.0925484305920790705f*x*y,
                      -1.0925484305920790705f*y*z,
                      0.31539156525252000603f*(3*z*z-1),
                      -1.0925484305920790705f*x*z);
    }

    [Differentiable]
    float4 shTerms2(float3 v)
    {
        float x=v.x,y=v.y,z=v.z;
        return float4(0.54627421529603953527f*(x*x-y*y),
                      -0.59004358992664351035f*y*(3*x*x-y*y),
                      2.8906114426405540554f*x*y*z,
                      -0.45704579946446573616f*y*(5*z*z-1));
    }

    [Differentiable]
    float4 shTerms3(float3 v)
    {
        float x=v.x,y=v.y,z=v.z;
        return float4(0.37317633259011539141f*z*(5*z*z-3),
                      -0.45704579946446573616f*x*(5*z*z-1),
                      1.4453057213202770277f*z*(x*x-y*y),
                      -0.59004358992664351035f*x*(x*x-3*y*y));
    }

    [Differentiable]
    public float shValue(float3 direction, float4 c0, float4 c1, float4 c2, float4 c3)
    {
        float3 v=normalize(direction);
        return dot(c0,shTerms0(v))+dot(c1,shTerms1(v))+dot(c2,shTerms2(v))+dot(c3,shTerms3(v));
    }

    public Checked<RealSH> shBasis(float3 d, uint degree)
    {
        RealSH sh;
        for(uint i=0;i<16;++i)sh.values[i]=0.f;
        if(degree>3)return {sh,Status.outOfRange};
        if(!all(isfinite(d)))return {sh,Status.nonFinite};
        float a=max(max(abs(d.x),abs(d.y)),abs(d.z));
        if(a==0.f)return {sh,Status.zeroLength};
        float3 v=normalize(d/a);
        uint count=(degree+1)*(degree+1);
        float4 terms[4]={shTerms0(v),shTerms1(v),shTerms2(v),shTerms3(v)};
        for(uint k=0;k<count;k++)sh.values[k]=terms[k/4][k%4];
        return {sh,Status.ok};
    }
}
