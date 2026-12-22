import almond.math.types;
import almond.math.linalg;
import almond.math.philox;
import almond.math.fractal_complex;

namespace almond
{
    // p and q are the first and second groups of four parameters. The weight is applied once.
    public struct FlameVariation
    {
        public uint kind,dimension;
        public float weight;
        public float4 p,q;
    }
    public struct FlameResult { public float4 point; public uint status; }
    float2 polarXY(float radius,float a){return radius*float2(cos(a),sin(a));}
    public FlameResult flameVary(FlameVariation v,float4 point,uint4 words,uint lastWord)
    {
        const float pi=3.14159265358979323846f;
        uint m=v.kind;
        uint expected=m==0?v.dimension:m==27?4:m>27?3:2;
        if(m>29||expected!=v.dimension)return {0,7};
        float4 p=v.p,q=v.q,z=0;
        float x=point.x,y=point.y,r=length(point.xy),rr=dot(point.xy,point.xy);
        float a=r==0?0:atan2(x,y);
        if(r==0&&(m==2||m==5||m==6||m==7||m==8||m==10))return {0,4};
        switch(m)
        {
            case 0:z=point;break;
            case 1:z.xy=sin(point.xy);break;
            case 2:z.xy=point.xy/rr;break;
            case 3:z.xy=fractalMul(point.xy,float2(sin(rr),cos(rr)));break;
            case 4:if(r!=0)z.xy=float2((x-y)*(x+y),2*x*y)/r;break;
            case 5:z.xy=float2(y/r+sin(r),x/r-cos(r))/r;break;
            case 6:z.xy=float2(x/rr,y);break;
            case 7:z.xy=float2(a/pi,r-1);break;
            case 8:z.xy=float2(sin(pi*r),cos(pi*r))*a/pi;break;
            case 9:z.xy=r*float2(sin(r*a),-cos(r*a));break;
            case 10:z.xy=point.xy*float2(cos(r),sin(r))/r;break;
            case 11:z.xy=float2(x<0?2*x:x,y<0?y*.5:y);break;
            case 12:z.xy=point.xy+p.xy*sin(point.yx/(p.zw*p.zw));break;
            case 13:z.xy=2*point.yx/(1+r);break;
            case 14:z.xy=point.xy+p.xy*sin(tan(3*point.yx));break;
            case 15:z.xy=polarXY(sqrt(r),a*.5+((words.x&1)!=0?pi:0));break;
            case 16:case 17:
            {
                if(r==0&&p.y/p.x<=0)return {0,4};
                uint j=uint(openUnitInterval(words.x)*abs(p.x));
                float phi=r==0?0:atan2(y,x);
                if(m==17&&(j&1)!=0)phi=-phi;
                z.xy=polarXY(pow(r,p.y/p.x),(phi+2*pi*j)/p.x);
                break;
            }
            case 18:case 22:
            {
                float2 u=m==22?point.xy:fractalMul(p.xy,point.xy)+p.zw;
                float2 d=m==22?float2(1,0)+p.x*point.xy+p.y*fractalMul(point.xy,point.xy):fractalMul(q.xy,point.xy)+q.zw;
                float largest=max(abs(d.x),abs(d.y));
                if(largest==0)return {0,4};
                d/=largest;
                z.xy=fractalMul(u/largest,float2(d.x,-d.y))/dot(d,d);
                break;
            }
            case 19:case 20:case 21:
            {
                float radius=openUnitInterval(words.y);
                if(m==20)radius+=openUnitInterval(words.z)+openUnitInterval(words.w)+openUnitInterval(lastWord)-2;
                z.xy=polarXY(radius,2*pi*openUnitInterval(words.x));
                if(m==21)z.xy*=point.xy;
                break;
            }
            case 23:
            {
                float d=pi*p.x*p.x;
                z.xy=polarXY(r,a+(fmod(a+p.y,d)>.5*d?-.5*d:.5*d));
                break;
            }
            case 24:
            {
                float d=p.x*p.x;
                if(r!=0)z.xy=polarXY(fmod(r+d,2*d)-d+r*(1-d),a);
                break;
            }
            case 25:z.xy=point.xy*(p.x+(p.y-p.x)*(.5+.5*sin(p.z*a)));break;
            case 26:z.xy=sin(p.xz*point.yx)-cos(p.yw*point.xy);break;
            case 27:z=hamilton({point},{point}).wxyz+p;break;
            case 28:
            {
                float len=length(point.xyz);if(len==0)return {0,4};
                float s=p.x/len;z.xyz=(point.xyz*s)*s;
                break;
            }
            case 29:
            {
                float3 n=normalize(p.xyz);
                z.xyz=point.xyz-2*(dot(n,point.xyz)-p.w)*n;
                break;
            }
            default:return {0,7};
        }
        z*=v.weight;
        if(!all(isfinite(z)))return {0,6};
        return {z,0};
    }
    public float4 flameRead4(StructuredBuffer<uint> src,uint i)
    {
        return asfloat(uint4(src[i],src[i+1],src[i+2],src[i+3]));
    }
    public FlameVariation flameVariation(StructuredBuffer<uint> src,uint i)
    {
        return {src[i],src[i+1],asfloat(src[i+2]),flameRead4(src,i+4),flameRead4(src,i+8)};
    }
    float4 flameAffine(StructuredBuffer<uint> src,uint i,float4 x)
    {
        float4 y=flameRead4(src,i+16);
        for(uint k=0;k<4;++k)y[k]+=dot(flameRead4(src,i+4*k),x);
        return y;
    }
    public FlameResult flameApply(StructuredBuffer<uint> src,uint i,float4 x,uint2 key,uint2 address,bool observe)
    {
        float4 p=flameAffine(src,i,x),y=0;
        for(uint j=0;j<src[i+41];++j)
        {
            FlameVariation variation=flameVariation(src,src[i+40]+12*j);
            if(variation.weight==0)continue;
            uint dimension=(observe?0x80000000u:0u)+8*(j+1);
            uint4 words=0;
            uint last=0;
            if(variation.kind>=15&&variation.kind<=21&&variation.kind!=18)
                words=philox4x32_10(uint4(address,dimension/4,0),key);
            if(variation.kind==20)last=philoxWord(key,uint4(address,dimension+4,0));
            FlameResult r=flameVary(variation,p,words,last);
            if(r.status!=0)return r;
            y+=r.point;
        }
        y=flameAffine(src,i+20,y);
        if(!all(isfinite(y)))return {0,6};
        return {y,0};
    }
}
