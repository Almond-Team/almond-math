import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;

namespace almond.cga3
{
    public struct Point { public float3 xyz; }
    public struct Expanded { public float3 xyz; public float plus,minus; }
    public struct Similarity { public float4 q; public float3 t; public float factor; }
    public struct Sphere { public Point center; public float radius; }
    public struct Circle { public Sphere sphere; public float3 normal; }
    public struct Roots { public uint count; public float2 parameters; }

    public Checked<Expanded> up(Point p)
    {
        float d=dot(p.xyz,p.xyz);
        Expanded v={p.xyz,.5f*(d-1.f),.5f*(d+1.f)};
        if(!finite(maxAbs(p.xyz))) return {v,Status.nonFinite};
        if(!finite(d) || v.minus-v.plus!=1.f) return {v,Status.outOfRange};
        return {v,Status.ok};
    }
    public Checked<Point> down(Expanded v)
    {
        if(!finite(v.plus)||!finite(v.minus)||!finite(maxAbs(v.xyz))) return {{v.xyz},Status.nonFinite};
        float w=v.minus-v.plus;
        if(w==0){
            if(any(v.xyz!=0)) return {{v.xyz},Status.outOfRange};
            return {{v.xyz},v.plus==0?Status.degenerate:Status.atInfinity};
        }
        float3 x=v.xyz/w;
        return {{x},finite(maxAbs(x))?Status.ok:Status.outOfRange};
    }
    public float metric(Expanded a,Expanded b)
    {return dot(a.xyz,b.xyz)+a.plus*b.plus-a.minus*b.minus;}
    public float metric(Point a,Point b)
    {return -.5f*lengthSquared(a.xyz-b.xyz);}
    public Checked<Similarity> similarity(Quaternion q,float3 t,float s)
    {
        Similarity m={q.wxyz,t,s};
        if(!finite(s) || !finite(maxAbs(t)) || !finite(maxAbs(q.wxyz))) return {m,Status.nonFinite};
        if(s<=0) return {m,Status.invalid};
        if(abs(norm(q.wxyz)-1.f)>0.00000762939453125f) return {m,Status.notUnit};
        return {m,Status.ok};
    }
    public Point apply(Similarity m,Point p)
    {
        float3 u=m.q.yzw;
        return {m.factor*(p.xyz+2.f*cross(u,cross(u,p.xyz)+m.q.x*p.xyz))+m.t};
    }
    public Checked<Similarity> compose(Similarity a,Similarity b)
    {
        float4 q=hamilton({a.q},{b.q}).wxyz;
        return similarity({tryNormalize(q).value},apply(a,{b.t}).xyz,a.factor*b.factor);
    }
    public bool incident(Sphere s,Point p,float tolerance)
    {return abs(norm(p.xyz-s.center.xyz)-s.radius)<=tolerance;}
    public Checked<Roots> intersect(Sphere s,Point origin,float3 direction)
    {
        Roots empty={0,float2(0)};
        if(!finite(maxAbs(s.center.xyz)) || !finite(s.radius) || !finite(maxAbs(origin.xyz))) return {empty,Status.nonFinite};
        if(s.radius<0) return {empty,Status.invalid};
        let u=tryNormalize(direction);
        if(u.status!=Status.ok) return {empty,u.status};
        float3 v=s.center.xyz-origin.xyz;
        float t=dot(v,u.value);
        float d=s.radius*s.radius-lengthSquared(v-t*u.value);
        if(!finite(d)) return {empty,Status.outOfRange};
        if(d<0) return {empty,Status.ok};
        float h=sqrt(d);
        return {{d==0?1u:2u,float2(t-h,t+h)},Status.ok};
    }
    public Checked<Circle> circle(Point a,Point b,Point c)
    {
        float3 u=b.xyz-a.xyz,v=c.xyz-a.xyz,n=cross(u,v);
        Circle outCircle={{a,0},n};
        if(!finite(maxAbs(n))) return {outCircle,Status.nonFinite};
        float d=dot(n,n);
        if(d==0) return {outCircle,Status.degenerate};
        float3 delta=(dot(u,u)*cross(v,n)+dot(v,v)*cross(n,u))/(2.f*d);
        outCircle.sphere.center.xyz+=delta;
        outCircle.sphere.radius=norm(delta);
        outCircle.normal=tryNormalize(n).value;
        return {outCircle,finite(maxAbs(delta))?Status.ok:Status.outOfRange};
    }
    public Checked<float3> tangent(Circle c,Point p,float tolerance)
    {
        float3 v=p.xyz-c.sphere.center.xyz;
        if(!incident(c.sphere,p,tolerance) || abs(dot(v,c.normal))>tolerance) return {v,Status.invalid};
        return tryNormalize(cross(c.normal,v));
    }
}
