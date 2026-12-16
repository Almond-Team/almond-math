import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;
import almond.math.transforms;

namespace almond
{
    public struct ClipConvention { public bool leftHanded, negativeOneToOne, reverseZ; }
    public struct Viewport { public float2 origin, extent; public bool down; }
    public struct Projection { public float4x4 m; public ClipConvention clip; public bool perspective; }
    public struct Reconstruction { public float4x4 inverseMatrix; public ClipConvention clip; public bool perspective; }
    public struct ViewRay { public float3 origin, direction; }

    public Checked<Affine<A,B>> lookAt<A,B>(Point3<A> eye, Point3<A> target, Direction3<A> up, bool leftHanded)
    {
        Affine<A,B> result={{(float3x3)0},float3(0)};
        let view=tryNormalize(target.xyz-eye.xyz);
        let vertical=tryNormalize(up.xyz);
        if(view.status!=Status.ok) return {result,view.status};
        if(vertical.status!=Status.ok) return {result,vertical.status};
        float3 forward=(leftHanded?1.f:-1.f)*view.value;
        float3 h=cross(vertical.value,forward);
        if(norm(h)<=0.00000095367431640625f) return {result,Status.degenerate};
        float3 right=tryNormalize(h).value;
        result.linear.m=float3x3(right,cross(forward,right),forward);
        result.translation=-mul(result.linear.m,eye.xyz);
        return {result,Status.ok};
    }
    public Checked<Projection> projection(float4 bounds,float2 range,ClipConvention c,bool perspective)
    {
        Projection p={(float4x4)0,c,perspective};
        if(!finite(maxAbs(bounds)) || !finite(maxAbs(range))) return {p,Status.nonFinite};
        float2 extent=bounds.yw-bounds.xz;
        float n=range.x,f=range.y;
        if(any(extent<=0) || n<=0 || f<=n) return {p,Status.invalid};
        float s=c.leftHanded?1.f:-1.f;
        float a=c.negativeOneToOne?-1.f:0.f;
        float b=1.f;
        if(c.reverseZ){b=a;a=1.f;}
        float2 k=2.f*(perspective?n:1.f)/extent;
        float2 shift=-(bounds.yw+bounds.xz)/extent;
        float z=perspective?(b*f-a*n)/(f-n):(b-a)/(f-n);
        float offset=perspective?(a-b)*n*f/(f-n):(a*f-b*n)/(f-n);
        p.m=float4x4(k.x,0,perspective?s*shift.x:0,perspective?0:shift.x,
                     0,k.y,perspective?s*shift.y:0,perspective?0:shift.y,
                     0,0,s*z,offset,0,0,perspective?s:0,perspective?0:1);
        for(int i=0;i<4;++i) if(!finite(maxAbs(p.m[i]))) return {p,Status.outOfRange};
        return {p,Status.ok};
    }
    public Checked<Projection> intrinsics(float2 focal,float2 center,Viewport vp,bool integerCenters,float2 range,ClipConvention c)
    {
        Projection invalid={(float4x4)0,c,true};
        if(!finite(maxAbs(focal)) || !finite(maxAbs(center))) return {invalid,Status.nonFinite};
        if(any(focal<=0)) return {invalid,Status.invalid};
        if(integerCenters) center+=.5f;
        float top=vp.down?center.y:vp.extent.y-center.y;
        return projection(float4(-center.x,vp.extent.x-center.x,top-vp.extent.y,top)*range.x/focal.xxyy,range,c,true);
    }
    public float4 toClip(Projection p,float3 v) { return mul(p.m,float4(v,1)); }
    public Checked<float3> divideWeight(float4 v)
    {
        if(!finite(maxAbs(v))) return {float3(0),Status.nonFinite};
        if(v.w==0) return {float3(0),Status.zeroWeight};
        float3 q=v.xyz/v.w;
        return {q,finite(maxAbs(q))?Status.ok:Status.outOfRange};
    }
    public Status validateViewport(Viewport vp)
    {
        if(!finite(maxAbs(vp.origin)) || !finite(maxAbs(vp.extent))) return Status.nonFinite;
        return any(vp.extent<=0)?Status.invalid:Status.ok;
    }
    public Checked<float3> toScreen(float3 ndc,Viewport vp,ClipConvention c)
    {
        let status=validateViewport(vp);
        if(status!=Status.ok) return {float3(0),status};
        if(!finite(maxAbs(ndc))) return {float3(0),Status.nonFinite};
        float2 xy=vp.origin+(.5f+.5f*ndc.xy*float2(1,vp.down?-1:1))*vp.extent;
        if(!finite(maxAbs(xy))) return {float3(0),Status.outOfRange};
        return {float3(xy,c.negativeOneToOne?ndc.z*.5f+.5f:ndc.z),Status.ok};
    }
    public Checked<float3> project(Projection p,float3 v,Viewport vp)
    {
        let ndc=divideWeight(toClip(p,v));
        if(ndc.status!=Status.ok) return ndc;
        return toScreen(ndc.value,vp,p.clip);
    }
    public Checked<Reconstruction> prepare(Projection p)
    {
        float det;
        let inv=invert(p.m,0.f,det);
        return {{inv.value,p.clip,p.perspective},inv.status};
    }
    public Checked<float3> unproject(Reconstruction r,float3 screen,Viewport vp)
    {
        let status=validateViewport(vp);
        if(status!=Status.ok) return {float3(0),status};
        if(!finite(maxAbs(screen))) return {float3(0),Status.nonFinite};
        float2 xy=(2.f*(screen.xy-vp.origin)/vp.extent-1.f)*float2(1,vp.down?-1:1);
        float z=r.clip.negativeOneToOne?screen.z*2.f-1.f:screen.z;
        return divideWeight(mul(r.inverseMatrix,float4(xy,z,1)));
    }
    public Checked<float3> unproject(Projection p,float3 screen,Viewport vp)
    {
        let r=prepare(p);
        if(r.status!=Status.ok) return {float3(0),r.status};
        return unproject(r.value,screen,vp);
    }
    public Checked<float> viewZ(Projection p,float depth)
    {
        float z=p.clip.negativeOneToOne?depth*2.f-1.f:depth;
        return tryDivide(p.m[2][3]-z*p.m[3][3],z*p.m[3][2]-p.m[2][2]);
    }
    public Checked<float> linearDepth(Projection p,float depth)
    {
        let result=viewZ(p,depth);
        return {result.value*(p.clip.leftHanded?1.f:-1.f),result.status};
    }
    public Checked<ViewRay> screenRay(Reconstruction r,float2 xy,Viewport vp)
    {
        let p=unproject(r,float3(xy,r.clip.reverseZ?1.f:0.f),vp);
        ViewRay ray={float3(0),float3(0)};
        if(p.status!=Status.ok) return {ray,p.status};
        if(!r.perspective) return {{p.value,float3(0,0,r.clip.leftHanded?1:-1)},Status.ok};
        let axis=tryNormalize(p.value);
        return {{float3(0),axis.value},axis.status};
    }
}
