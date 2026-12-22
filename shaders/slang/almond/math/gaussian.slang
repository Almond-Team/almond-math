namespace almond::math::gs
{
    [Differentiable]
    public float sigmoid(float x)
    {
        if(x>=0) return 1.f/(1.f+exp(-x));
        float a=exp(x);
        return a/(1.f+a);
    }

    [Differentiable]
    public float3x3 symmetric(float3 a, float3 b)
    {
        return float3x3(a.x,a.y,a.z, a.y,b.x,b.y, a.z,b.y,b.z);
    }

    [Differentiable]
    public float3x3 transformShape(float3x3 a, float3x3 covariance)
    {
        return mul(mul(a,covariance),transpose(a));
    }

    [Differentiable]
    public float3x3 principalFactor(float4 wxyz, float3 logScale)
    {
        float4 q=normalize(wxyz);
        float w=q.x,x=q.y,y=q.z,z=q.w;
        float3 s=exp(logScale);
        return float3x3(float3(1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w))*s,
                        float3(2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w))*s,
                        float3(2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))*s);
    }
}
