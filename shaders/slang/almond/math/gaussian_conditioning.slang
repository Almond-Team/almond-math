import almond.math.types;

namespace almond::math::gs
{
    // Axis slots (time,dx,dy,dz). A missing block is independent with identity
    // covariance, zero cross-block and zero residual. Only SPD conditions.
    public struct Joint : IDifferentiable
    {
        public float3x3 xx;
        public float3x4 xu;
        public float4x4 uu;
    }
    public struct Prepared : IDifferentiable
    {
        public float3x3 residual;
        public float3x4 whitened;
        public float4x4 lower;
        public float3x3 directionLower;
    }

    [Differentiable]
    public float3x3 lower3(float3x3 c)
    {
        float a=sqrt(c[0][0]);
        float b=c[1][0]/a, d=c[2][0]/a;
        float e=sqrt(c[1][1]-b*b);
        float f=(c[2][1]-b*d)/e;
        return float3x3(a,0,0,b,e,0,d,f,sqrt(c[2][2]-d*d-f*f));
    }
    [Differentiable]
    public float3 solve3(float3x3 l,float3 b)
    {
        float x=b.x/l[0][0];
        float y=(b.y-x*l[1][0])/l[1][1];
        return float3(x,y,(b.z-x*l[2][0]-y*l[2][1])/l[2][2]);
    }
    [Differentiable]
    public float4 solve4(float4x4 l,float4 b)
    {
        float x=b.x/l[0][0];
        float3x3 ld=float3x3(l[1].yzw,l[2].yzw,l[3].yzw);
        return float4(x,solve3(ld,b.yzw-x*float3(l[1].x,l[2].x,l[3].x)));
    }

    [Differentiable]
    public float3x3 outer3(float3 a,float3 b) { return float3x3(a.x*b,a.y*b,a.z*b); }

    [Differentiable]
    public Prepared prepare(Joint j)
    {
        float a=sqrt(j.uu[0][0]);
        float3 dt=j.uu[0].yzw/a;
        float3x3 dd=float3x3(j.uu[1].yzw,j.uu[2].yzw,j.uu[3].yzw);
        float3x3 ld=lower3(dd-outer3(dt,dt));
        float4x4 l=float4x4(float4(a,0,0,0),float4(dt.x,ld[0]),float4(dt.y,ld[1]),float4(dt.z,ld[2]));
        float3x4 d=float3x4(solve4(l,j.xu[0]),solve4(l,j.xu[1]),solve4(l,j.xu[2]));
        return {j.xx-mul(d,transpose(d)),d,l,lower3(dd)};
    }
    public bool validPrepared(Prepared p)
    {
        float4 diag=float4(p.lower[0].x,p.lower[1].y,p.lower[2].z,p.lower[3].w);
        return all(isfinite(diag)) && all(diag>0) && all(isfinite(p.residual[0])) &&
               all(isfinite(p.residual[1])) && all(isfinite(p.residual[2]));
    }
    // Time first. A reusable partial result retains the original angular marginal.
    public struct Partial : IDifferentiable
    {
        public float3 center;
        public float3 directionShift;
        public float timeSquared;
    }
    [Differentiable]
    public Partial timeSlice(Prepared p,float3 center,float dt)
    {
        float z=dt/p.lower[0].x;
        return {center+z*float3(p.whitened[0].x,p.whitened[1].x,p.whitened[2].x),
                z*float3(p.lower[1].x,p.lower[2].x,p.lower[3].x),z*z};
    }

    public struct Section : IDifferentiable
    {
        public float3 center;
        public float3 squared; // marginal time, marginal direction, joint
    }
    [Differentiable]
    public Section directionSlice(Prepared p,Partial t,float3 delta)
    {
        float3 marginal=solve3(p.directionLower,delta);
        float3x3 l=float3x3(p.lower[1].yzw,p.lower[2].yzw,p.lower[3].yzw);
        float3 v=solve3(l,delta-t.directionShift);
        return {t.center+mul(p.whitened,float4(0,v)),
            float3(t.timeSquared,dot(marginal,marginal),t.timeSquared+dot(v,v))};
    }
    [Differentiable]
    public Section section(Prepared p,float3 center,float4 delta)
    {
        float4 z=solve4(p.lower,delta);
        float3 d=solve3(p.directionLower,delta.yzw);
        return {center+mul(p.whitened,z),float3(z.x*z.x,dot(d,d),dot(z,z))};
    }
    public enum Alpha : uint { constant, joint, temporal, angular, separate }
    [Differentiable]
    public float logVisibility(float3 q,float2 lambda,no_diff Alpha profile)
    {
        if(profile==Alpha.joint) return -.5f*q.z;
        if(profile==Alpha.temporal) return -.5f*lambda.x*q.x;
        if(profile==Alpha.angular) return -lambda.y*q.y;
        if(profile==Alpha.separate) return -.5f*dot(lambda,q.xy);
        return 0.f;
    }
}
