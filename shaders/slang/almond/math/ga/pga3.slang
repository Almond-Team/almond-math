import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;

namespace almond.pga3
{
    public struct Point { public float3 numerator; public float weight; }
    public struct Plane { public float3 normal; public float offset; }
    public struct Line { public float3 direction,moment; }
    public enum Kind { finitePoint, ideal, degenerate }
    public struct Motor { public float4 real,dual; }
    public float metric(float4 a,float4 b){return dot(a.yzw,b.yzw);}
    public Checked<Motor> motor(Quaternion q,float3 translation)
    {
        Motor m={q.wxyz,float4(0)};
        if(!finite(maxAbs(translation)) || !finite(maxAbs(q.wxyz))) return {m,Status.nonFinite};
        if(abs(norm(q.wxyz)-1.f)>0.00000762939453125f) return {m,Status.notUnit};
        m.dual=hamilton({float4(0,.5f*translation)},q).wxyz;
        return {m,finite(maxAbs(m.dual))?Status.ok:Status.outOfRange};
    }
    public float2x4 coefficients(Motor m)
    {
        return float2x4(m.real.x,-m.dual.y,-m.dual.z,-m.real.w,-m.dual.w,m.real.z,-m.real.y,-m.dual.x);
    }
    public Motor reverse(Motor m)
    {
        float4 conjugate=float4(1,-1,-1,-1);
        return {m.real*conjugate,m.dual*conjugate};
    }
    public Motor product(Motor a,Motor b)
    {
        return {hamilton({a.real},{b.real}).wxyz,
                hamilton({a.real},{b.dual}).wxyz+hamilton({a.dual},{b.real}).wxyz};
    }
    public Motor compose(Motor after,Motor before)
    {
        Motor m=product(after,before);
        float s=norm(m.real);
        m.real/=s; m.dual/=s;
        m.dual-=dot(m.real,m.dual)*m.real;
        return m;
    }
    public float3 translation(Motor m)
    {return 2.f*hamilton({m.dual},{reverse(m).real}).wxyz.yzw;}
    float3 turn(Motor m,float3 v)
    {float3 u=m.real.yzw; return v+2.f*cross(u,cross(u,v)+m.real.x*v);}
    public Point apply(Motor m,Point p)
    {return {turn(m,p.numerator)+p.weight*translation(m),p.weight};}
    public Plane apply(Motor m,Plane p)
    {float3 n=turn(m,p.normal);return {n,p.offset-dot(n,translation(m))};}
    public Line apply(Motor m,Line l)
    {float3 v=turn(m,l.direction);return {v,turn(m,l.moment)+cross(translation(m),v)};}
    public Kind kind(Point p)
    {return p.weight!=0?Kind.finitePoint:any(p.numerator!=0)?Kind.ideal:Kind.degenerate;}
    public Kind kind(Line l)
    {return any(l.direction!=0)?Kind.finitePoint:any(l.moment!=0)?Kind.ideal:Kind.degenerate;}
    public Kind kind(Plane p)
    {return any(p.normal!=0)?Kind.finitePoint:p.offset!=0?Kind.ideal:Kind.degenerate;}
    public Line join(Point a,Point b)
    {return {a.weight*b.numerator-b.weight*a.numerator,cross(a.numerator,b.numerator)};}
    public Plane join(Point p,Line l)
    {return {p.weight*l.moment+cross(l.direction,p.numerator),-dot(l.moment,p.numerator)};}
    public Line meet(Plane a,Plane b)
    {return {cross(a.normal,b.normal),a.offset*b.normal-b.offset*a.normal};}
    public Point meet(Line l,Plane p)
    {return {cross(p.normal,l.moment)-p.offset*l.direction,dot(p.normal,l.direction)};}
    public Checked<float> pick(float3 origin,float3 direction,Plane plane)
    {
        if(!finite(maxAbs(origin)) || !finite(maxAbs(direction)) || !finite(maxAbs(plane.normal)) || !finite(plane.offset))
            return {0.f,Status.nonFinite};
        if(maxAbs(direction)==0 || kind(plane)!=Kind.finitePoint) return {0.f,Status.degenerate};
        Point a={origin,1},b={direction,0};
        Point p=meet(join(a,b),plane);
        if(kind(p)!=Kind.finitePoint) return {0.f,kind(p)==Kind.ideal?Status.atInfinity:Status.degenerate};
        float t=dot(p.numerator/p.weight-origin,direction)/dot(direction,direction);
        return {t,t>=0?Status.ok:Status.outOfRange};
    }
}
