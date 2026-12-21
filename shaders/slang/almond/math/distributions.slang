import almond.math.types;

namespace almond
{
    public Checked<float> normalSample(float2 u, float mean, float sigma)
    {
        if (!all(isfinite(u)) || !isfinite(mean) || !isfinite(sigma)) return {0.f,Status.nonFinite};
        if (u.x<=0.f || u.x>=1.f || u.y<0.f || u.y>=1.f || sigma<=0.f) return {0.f,Status.invalid};
        // Reduce the phase before converting to radians near the zeros of cosine.
        float angle=abs(u.y-0.5f)-0.25f;
        // On some devices native sin rounds a neighbourhood of pi/2 to 1.
        // The odd series on [-pi/2, pi/2] has truncation error below 6e-8.
        float x=6.283185307179586f*angle;
        float t=x*x;
        float p=-1.f/39916800.f;
        p=1.f/362880.f+t*p;
        p=-1.f/5040.f+t*p;
        p=1.f/120.f+t*p;
        p=-1.f/6.f+t*p;
        float z=sqrt(-2.f*log(u.x))*x*(1.f+t*p);
        float result=mean+sigma*z;
        if (!isfinite(result)) return {0.f,Status.outOfRange};
        return {result,Status.ok};
    }

    public Checked<float> logNormalSample(float2 u, float mu, float sigma)
    {
        let normal=normalSample(u,mu,sigma);
        if (normal.status!=Status.ok) return normal;
        float result=exp(normal.value);
        if (!isfinite(result) || result==0.f) return {0.f,Status.outOfRange};
        return {result,Status.ok};
    }

    public Checked<float> exponentialSample(float u, float rate)
    {
        if (!isfinite(u) || !isfinite(rate)) return {0.f,Status.nonFinite};
        if (u<=0.f || u>=1.f || rate<=0.f) return {0.f,Status.invalid};
        float result=-log(u)/rate;
        if (!isfinite(result)) return {0.f,Status.outOfRange};
        return {result,Status.ok};
    }
}
