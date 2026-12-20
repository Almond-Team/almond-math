import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.transforms;
import almond.math.numeric;

namespace almond
{
    // Match the WXYZ rounding order of the portable CPU path.
    public float orderedDot(float4 a,float4 b)
    {
        precise float4 p=a*b;
        precise float s=p.x+p.y;
        precise float t=s+p.z;
        precise float result=t+p.w;
        return result;
    }
    public bool oppositeHemisphere(float4 refQ,float4 q)
    {
        float d=orderedDot(refQ,q);
        if(d!=0) return d<0;
        for(int i=1;i<=3;++i)
        {
            int j=i%3+1,k=j%3+1;
            float x=orderedDot(float4(refQ.x,-refQ[i],-refQ[j],refQ[k]),float4(q[i],q.x,q[k],q[j]));
            if(x!=0) return x<0;
        }
        return false;
    }
    public struct SkinBlend { public RigidPair pair; public uint pivot; public uint flips; }
    public Status checkInfluences(uint4 indices,uint count,float4 weights)
    {
        if(any(indices>=count)) return Status.outOfRange;
        if(!all(isfinite(weights))) return Status.nonFinite;
        if(any(weights<0)) return Status.invalid;
        return any(weights>0)?Status.ok:Status.zeroWeight;
    }
    public Checked<SkinBlend> dqs4(RigidPair palette[4],uint4 indices,float4 weights)
    {
        SkinBlend zero={{float4(0),float4(0)},0,0};
        Status status=checkInfluences(indices,4,weights);
        if(status!=Status.ok) return {zero,status};
        uint pivot=0;
        for(uint i=0;i<4;++i)
        {
            RigidPair p=palette[indices[i]];
            if(!all(isfinite(p.real))||!all(isfinite(p.dual))) return {zero,Status.nonFinite};
            if(abs(norm(p.real)-1.f)>0.00000762939453125f) return {zero,Status.notUnit};
            if(abs(dot(p.real,p.dual/max(1.f,maxAbs(p.dual))))>0.00000762939453125f) return {zero,Status.invalid};
            if(weights[i]>weights[pivot]) pivot=i;
        }
        weights/=weights[pivot];
        weights/=weights.x+weights.y+weights.z+weights.w;
        float4 refQ=palette[indices[pivot]].real;
        float4 a=0,b=0;
        uint mask=0;
        for(uint i=0;i<4;++i)
        {
            if(weights[i]==0) continue;
            RigidPair p=palette[indices[i]];
            bool flip=oppositeHemisphere(refQ,p.real);
            if(flip) mask|=1u<<i;
            float w=flip?-weights[i]:weights[i];
            a+=p.real*w; b+=p.dual*w;
        }
        float n=norm(a);
        if(n<0.00000762939453125f) return {zero,Status.zeroLength};
        float4 q=a/n,d=b/n;
        d-=q*dot(q,d);
        if(!all(isfinite(q))||!all(isfinite(d))) return {zero,Status.outOfRange};
        return {{{q,d},pivot,mask},Status.ok};
    }
    public float3 skinTranslation(RigidPair p)
    { return 2.f*hamilton({p.dual},{p.real*float4(1,-1,-1,-1)}).wxyz.yzw; }
    public Point3<B> skinPoint<A,B>(RigidPair p,Point3<A> x)
    {
        Rotation<A,B> r={p.real};
        Direction3<A> d={x.xyz};
        return {rotate(r,d).xyz+skinTranslation(p)};
    }
    public Normal3<B> skinNormal<A,B>(RigidPair p,Normal3<A> x)
    {
        Rotation<A,B> r={p.real};
        Direction3<A> d={x.xyz};
        return {rotate(r,d).xyz};
    }
}
