import almond.math.types;
import almond.math.linalg;
namespace almond
{
    public float3 foldBox(float3 x,float r){return 2*clamp(x,-r,r)-x;}
    public float3 foldSphere(float3 x,float inner,float outer)
    {
        float s=outer/clamp(length(x),inner,outer);
        return (x*s)*s;
    }
    public float3 foldPlane(float3 x,float3 normal,float offset)
    {
        return x-2*min(0.f,dot(x,normal)-offset)*normal;
    }
    public float3 foldInvert(float3 x,float radius,out bool valid)
    {
        float r=length(x);
        valid=r>0;
        if(!valid)return 0;
        return (x*(radius/r))*(radius/r);
    }
    public float3 foldAngles(float3 x,float2 factors)
    {
        float r=length(x);
        if(r==0)return 0;
        float t=acos(clamp(x.z/r,-1.f,1.f))*factors.x;
        float p=all(x.xy==0)?0:atan2(x.y,x.x)*factors.y;
        return r*float3(sin(t)*cos(p),sin(t)*sin(p),cos(t));
    }
    public float3 foldRadial(float3 x,float power)
    {
        float r=length(x);
        return r==0?float3(0):x/r*pow(r,power);
    }
    public float3 foldRotate(float3 x,uint i,uint j,float radians)
    {
        float a=x[i],b=x[j],s=sin(radians),c=cos(radians);
        x[i]=c*a-s*b;x[j]=s*a+c*b;
        return x;
    }
    public float3 foldAffine(float3 x,uint3 axes,float scale,float3 shift)
    {
        return float3(x[axes.x],x[axes.y],x[axes.z])*scale+shift;
    }
    public struct SpatialParams
    {
        public uint family,limit;
        public float power,factor,inner,outer,slice,bailout;
        public float4 julia;
    }
    public struct SpatialProbe
    {
        public float4 state;
        public float stretch,estimate;
        public uint index,status;
    }
    public void spatialStep(SpatialParams p,float3 seed,inout SpatialProbe s)
    {
        uint kind=p.family==6?((s.index&1)==0?0:1):p.family;
        float3 x=s.state.xyz;
        float r=length(s.state);
        if(kind==0)
        {
            x=foldRadial(foldAngles(x,float2(p.power)),p.power)+seed;
            s.stretch=p.power*pow(r,p.power-1)*s.stretch+1;
        }
        else if(kind==1||kind==2)
        {
            if(kind==2)x=abs(x.zyx);
            x=foldBox(x,1);
            float ratio=p.outer/clamp(length(x),p.inner,p.outer);
            s.stretch=abs(p.factor)*ratio*ratio*s.stretch+1;
            x=foldSphere(x,p.inner,p.outer)*p.factor+seed;
        }
        else if(kind==3)
        {
            float4 q=s.state.wxyz;
            float4 value=hamilton({q},{q}).wxyz+p.julia;
            x=value.yzw;
            s.state.w=value.x;s.stretch*=2*r;
        }
        else if(kind==4)
        {
            if(x.x+x.y<0)x.xy=-x.yx;
            if(x.x+x.z<0)x.xz=-x.zx;
            if(x.y+x.z<0)x.yz=-x.zy;
            x=x*p.factor-(p.factor-1);
            s.stretch*=abs(p.factor);
        }
        else if(kind==5)
        {
            x-=2*floor((x+1)*.5);
            float rr=dot(x,x);
            if(rr==0){s.status=4;return;}
            float m=p.factor/rr;
            x*=m;
            s.stretch*=abs(m);
        }
        else {s.status=7;return;}
        s.state.xyz=x;
        ++s.index;
        if(!all(isfinite(s.state))||!isfinite(s.stretch))s.status=6;
    }
    public SpatialProbe spatialProbe(SpatialParams p,float3 seed)
    {
        SpatialProbe s={};
        s.state=float4(seed,p.family==3?p.slice:0);
        s.stretch=1;
        if(p.family==7){s.estimate=length(seed)-1;return s;}
        if(p.family>6||p.power<=1||p.inner<=0||p.outer<p.inner||p.bailout<=1){s.status=7;return s;}
        while(s.index<p.limit&&length(s.state)<=p.bailout&&s.status==0)spatialStep(p,seed,s);
        float r=length(s.state),d=max(s.stretch,1.1920929e-7f);
        s.estimate=(p.family==0||p.family==3)?(r==0?0:.5*r*log(r)/d):(r-1)/d;
        if(!isfinite(s.estimate))s.status=6;
        return s;
    }

    public struct SpatialRay
    {
        public float t,value;
        public uint samples,refined,stop,result;
    }
    public SpatialRay spatialMarch(SpatialParams p,float3 origin,float3 direction,float2 interval,
                                   float tolerance,uint budget,uint refinements)
    {
        SpatialRay hit={};
        bool bracket=false;
        float next=interval.x,left=0,lo=0,hi=0;
        if(next<0||next>interval.y||tolerance<=0||abs(length(direction)-1)>1.e-5){hit.stop=5;return hit;}
        while(true)
        {
            if((!bracket&&hit.samples>=budget)||(bracket&&hit.refined>=refinements)){hit.stop=4;break;}
            float previous=hit.t,old=hit.value;
            hit.t=next;
            SpatialProbe s=spatialProbe(p,origin+direction*hit.t);
            ++hit.samples;
            if(bracket)++hit.refined;
            if(s.status!=0){hit.stop=3;break;}
            hit.value=s.estimate;
            float step=abs(hit.value);
            if(step<=tolerance){hit.stop=1;hit.result=1;break;}
            if(bracket)
            {
                if((left<0)==(hit.value<0))lo=hit.t;else hi=hit.t;
            }
            else if(hit.samples>1&&((old<0)!=(hit.value<0)))
            {
                bracket=true;lo=previous;hi=hit.t;left=old;
            }
            if(bracket)
            {
                next=.5*(lo+hi);
                if(next==lo||next==hi){hit.stop=3;break;}
                continue;
            }
            if(step>interval.y-hit.t)
            {
                hit.stop=2;
                if(p.family==7)hit.result=2;
                break;
            }
            next=min(hit.t+step,interval.y);
            if(next<=hit.t){hit.stop=3;break;}
        }
        return hit;
    }
}
