import almond.math.types;
import almond.math.linalg;
import almond.math.fractal_complex;

namespace almond
{
    public struct Hyper
    {
        public float4 lo,hi;
    }
    public Hyper hyperLoad(StructuredBuffer<uint> src,uint i)
    {
        return {float4(fractalPair(src,i),fractalPair(src,i+2)),float4(fractalPair(src,i+4),fractalPair(src,i+6))};
    }
    public Hyper hyperAdd(Hyper x,Hyper y) { return {x.lo+y.lo,x.hi+y.hi}; }
    float4 hq(float4 x,float4 y) { return hamilton({x},{y}).wxyz; }
    float4 hc(float4 x) { return x*float4(1,-1,-1,-1); }
    float4 bi(float4 x,float4 y)
    {
        return float4(fractalMul(x.xy,y.xy)-fractalMul(x.zw,y.zw),
                      fractalMul(x.xy,y.zw)+fractalMul(x.zw,y.xy));
    }
    public Hyper hyperConjugate(uint kind,Hyper x)
    {
        if(kind<3)return {float4(x.lo.x,-x.lo.y,0,0),0};
        if(kind<5)return {hc(x.lo),0};
        if(kind==5)return {float4(x.lo.xy,-x.lo.zw),0};
        return {kind==8?hc(x.lo):x.lo,-x.hi};
    }
    public Hyper hyperProduct(uint kind,Hyper x,Hyper y)
    {
        float4 a=x.lo,b=x.hi,c=y.lo,d=y.hi;
        if(kind<3)
        {
            float s=kind==0?-1.f:kind==1?0.f:1.f;
            return {float4(a.x*c.x+s*a.y*c.y,a.x*c.y+a.y*c.x,0,0),0};
        }
        if(kind==3)return {hq(a,c),0};
        if(kind==4)
        {
            float3 v=cross(a.yzw,c.yzw)*float3(-1,1,1);
            return {float4(a.x*c.x-a.y*c.y+dot(a.zw,c.zw),a.x*c.yzw+c.x*a.yzw+v),0};
        }
        if(kind==5)return {bi(a,c),0};
        if(kind==6)return {hq(a,c)-hq(b,d),hq(a,d)+hq(b,c)};
        if(kind==7)return {bi(a,c)-bi(b,d),bi(a,d)+bi(b,c)};
        return {hq(a,c)-hq(hc(d),b),hq(d,a)+hq(b,hc(c))};
    }
    public bool hyperFinite(Hyper x) {return all(isfinite(x.lo)) && all(isfinite(x.hi));}
    bool beyond(float m,float c) { return m>.5+sqrt(.25+c); }
    float2 leaf(float4 x,float s) { return x.xy+s*float2(-x.w,x.z); }
    public bool hyperEscape(uint kind,Hyper x,Hyper c)
    {
        if(kind==0)return beyond(length(x.lo.xy),length(c.lo.xy));
        if(kind==1)return beyond(abs(x.lo.x),abs(c.lo.x));
        if(kind==2)return beyond(abs(x.lo.x+x.lo.y),abs(c.lo.x+c.lo.y))||
                          beyond(abs(x.lo.x-x.lo.y),abs(c.lo.x-c.lo.y));
        if(kind==3 || kind==8)return beyond(length(float2(length(x.lo),length(x.hi))),length(float2(length(c.lo),length(c.hi))));
        if(kind==5 || kind==7)
        {
            for(int i=-1;i<=1;i+=2)
            {
                float2 z=leaf(x.lo,i),p=leaf(c.lo,i);
                float2 w=leaf(x.hi,i),q=leaf(c.hi,i);
                float2 u=float2(-w.y,w.x),v=float2(-q.y,q.x);
                if(beyond(length(z+u),length(p+v))||beyond(length(z-u),length(p-v)))return true;
            }
        }
        return false;
    }
    public void hyperStep(uint kind,uint order,Hyper a,Hyper b,Hyper c,inout Hyper z,inout Hyper dz)
    {
        Hyper sq=hyperProduct(kind,z,z);
        Hyper dir=hyperAdd(hyperProduct(kind,z,dz),hyperProduct(kind,dz,z));
        if(order==2)
        {
            Hyper za=hyperProduct(kind,z,a);
            sq=hyperProduct(kind,za,z);
            dir=hyperAdd(hyperProduct(kind,hyperProduct(kind,dz,a),z),hyperProduct(kind,za,dz));
        }
        else if(order!=0)
        {
            Hyper r=hyperConjugate(kind,b);
            if(order==4)
            {
                sq=hyperProduct(kind,sq,r);
                dir=hyperProduct(kind,dir,r);
            }
            sq=hyperProduct(kind,a,sq);
            dir=hyperProduct(kind,a,dir);
            if(order==3)
            {
                sq=hyperProduct(kind,sq,r);
                dir=hyperProduct(kind,dir,r);
            }
        }
        z=hyperAdd(sq,c);
        dz=dir;
    }
}
