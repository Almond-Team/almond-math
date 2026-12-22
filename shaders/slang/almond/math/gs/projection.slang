import almond.math.types;
import almond.math.differentiation;

namespace almond::math::gs
{
    [Differentiable]
    public float det2(float3 c) { return c.x*c.z-c.y*c.y; }

    // Smooth primitives require a positive definite covariance. The checked
    // boundary below rejects degenerate ellipses before taking a reciprocal.
    [Differentiable]
    public float3 conic(float3 c) { return float3(c.z,-c.y,c.x)/det2(c); }

    [Differentiable]
    public float weight(float3 q,float2 d)
    {
        return exp(-.5f*(q.x*d.x*d.x+2.f*q.y*d.x*d.y+q.z*d.y*d.y));
    }

    [Differentiable]
    public float3 ewa(float3 p,float3x3 c,float2 focal)
    {
        float2 s=focal/p.z;
        float2 d=-s*p.xy/p.z;
        float2x3 j=float2x3(s.x,0,d.x,0,s.y,d.y);
        float2x2 result=mul(mul(j,c),transpose(j));
        return float3(result[0].x,result[0].y,result[1].y);
    }

    public struct Footprint { public float3 covariance, inverse; public float peak; }
    public Checked<Footprint> filter(float3 c,float variance,bool compensate)
    {
        Footprint zero={float3(0),float3(0),0};
        if(!all(isfinite(c)) || !isfinite(variance)) return {zero,Status.nonFinite};
        float3 f=c+float3(variance,0,variance);
        float s=max(f.x,f.z);
        if(variance<0 || any(c.xz<0) || !(s>0) || !isfinite(s)) return {zero,Status.invalid};
        float original=det2(c/s), finalDet=det2(f/s);
        if(original<0 || (compensate && original==0) || !(finalDet>0)) return {zero,Status.degenerate};
        float3 q=conic(f/s)/s;
        if(!all(isfinite(q))) return {zero,Status.outOfRange};
        return {{f,q,compensate?sqrt(original/finalDet):1.f},Status.ok};
    }
    public float2 halfExtent(float3 c,float amplitude,float threshold)
    {
        if(amplitude<=threshold) return float2(0);
        return sqrt(2.f*(log(amplitude)-log(threshold))*c.xz);
    }

    [Differentiable]
    public float2 rayPeak(float3 origin,float3 direction,no_diff float2 range)
    {
        // Both vectors are in whitened coordinates. t is still in original ray units.
        float t=clamp(-dot(origin,direction)/dot(direction,direction),range.x,range.y);
        float3 v=origin+t*direction;
        return float2(t,exp(-.5f*dot(v,v)));
    }

    // tangents can be skew. Return (u,v,ray parameter).
    [Differentiable]
    public float3 diskHit(float3 relativeOrigin,float3 ray,float3 a,float3 b)
    {
        float3 n=cross(a,b);
        float t=-dot(relativeOrigin,n)/dot(ray,n);
        float3 d=relativeOrigin+t*ray;
        return float3(dot(cross(d,b),n)/dot(n,n),dot(cross(a,d),n)/dot(n,n),t);
    }
    public Checked<float3> intersectDisk(float3 origin,float3 ray,float3 a,float3 b)
    {
        float3 n=cross(a,b);
        if(abs(dot(n,ray))<=1e-6f*length(n)*length(ray)) return {float3(0),Status.degenerate};
        float3 result=diskHit(origin,ray,a,b);
        if(!all(isfinite(result))) return {float3(0),Status.nonFinite};
        return {result,result.z<0?Status.outOfRange:Status.ok};
    }

    // External point projections allow nonlinear cameras with their own validity policy.
    public struct Moments { public float2 center; public float3 covariance; }
    public Checked<Moments> sigmaMoments(float2 points[7],float alpha,float beta,float kappa,float periodX)
    {
        Moments m={float2(0),float3(0)};
        float r=alpha*alpha*(3.f+kappa);
        if(!(r>0) || periodX<0) return {m,Status.invalid};
        float2 d[7];
        float2 mean=0;
        for(int i=0;i<7;++i)
        {
            if(!all(isfinite(points[i]))) return {m,Status.nonFinite};
            d[i]=points[i]-points[0];
            if(periodX>0) d[i].x-=round(d[i].x/periodX)*periodX;
            mean+=d[i]*(.5f/r);
        }
        m.center=points[0]+mean;
        if(periodX>0) m.center.x-=floor(m.center.x/periodX)*periodX;
        for(int i=0;i<7;++i)
        {
            float2 v=d[i]-mean;
            m.covariance+=(i==0?2.f-3.f/r-alpha*alpha+beta:.5f/r)*v.xxy*v.xyy;
        }
        return {m,Status.ok};
    }
}
