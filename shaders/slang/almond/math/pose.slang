import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.transforms;
import almond.math.algebra_groups;
import almond.math.numeric;
namespace almond
{
    public struct Twist<F> { public float3 omega; public float3 velocity; }
    public struct Wrench<F> { public float3 angular; public float3 linear; }
    public Rigid<F,F> expMotion<F>(Twist<F> step)
    {
        float3 w=step.omega,v=step.velocity;
        float z=dot(w,w), theta=sqrt(z);
        float s=sin(0.5f*theta);
        float a=z<0.01f ? 0.5f-z/24.f+z*z/720.f : 2.f*s*s/z;
        float b=z<0.01f ? 1.f/6.f-z/120.f+z*z/5040.f : (1.f-sin(theta)/theta)/z;
        float c=z<0.01f ? 0.5f-z/48.f+z*z/3840.f : s/theta;
        float3 cross1=cross(w,v);
        return {{float4(cos(0.5f*theta),w*c)},v+a*cross1+b*cross(w,cross1)};
    }
    public Rigid<A,B> leftUpdate<A,B>(Rigid<A,B> pose,Twist<B> step)
    { return compose(expMotion(step),pose); }
    public Rigid<A,B> rightUpdate<A,B>(Rigid<A,B> pose,Twist<A> step)
    { return compose(pose,expMotion(step)); }
    public Twist<B> adjoint<A,B>(Rigid<A,B> pose,Twist<A> step)
    {
        Direction3<A> w={step.omega},v={step.velocity};
        float3 rotated=rotate(pose.rotation,w).xyz;
        return {rotated,rotate(pose.rotation,v).xyz+cross(pose.translation,rotated)};
    }
    // Signed focal lengths include the screen Y convention. The camera looks along +Z.
    public struct PoseRows<F> { public float3 du; public float3 dv; public float3 lever; }
    public Checked<float2> residual<F>(Point3<F> p,float2 focal,float2 centerMinusTarget)
    {
        if (!all(isfinite(p.xyz)) || !all(isfinite(focal)) || !all(isfinite(centerMinusTarget)))
            return {float2(0),Status.nonFinite};
        if(p.xyz.z<=0) return {float2(0),Status.outOfRange};
        float2 r=focal*(p.xyz.xy/p.xyz.z)+centerMinusTarget;
        if(!all(isfinite(r))) return {float2(0),Status.outOfRange};
        return {r,Status.ok};
    }
    public Checked<PoseRows<F>> leftRows<F>(Point3<F> p,float2 focal)
    {
        PoseRows<F> zero={float3(0),float3(0),float3(0)};
        let check=residual(p,focal,float2(0));
        if(check.status!=Status.ok) return {zero,check.status};
        float2 d=focal/p.xyz.z;
        float2 z=-check.value/p.xyz.z;
        if(!all(isfinite(d)) || !all(isfinite(z))) return {zero,Status.outOfRange};
        return {{float3(d.x,0,z.x),float3(0,d.y,z.y),p.xyz},Status.ok};
    }
    public Checked<PoseRows<A>> rightRows<A,B>(Rigid<A,B> pose,Point3<A> p,float2 focal)
    {
        let l=leftRows(transform(pose,p),focal);
        Direction3<B> u={l.value.du},v={l.value.dv};
        let inv=reverseRotation(pose.rotation);
        return {{rotate(inv,u).xyz,rotate(inv,v).xyz,p.xyz},l.status};
    }
    public float2 poseJvp<F>(PoseRows<F> rows,Twist<F> delta)
    {
        float3 d=cross(delta.omega,rows.lever)+delta.velocity;
        return float2(dot(rows.du,d),dot(rows.dv,d));
    }
    public Wrench<F> poseVjp<F>(PoseRows<F> rows,float2 seed)
    {
        float3 b=rows.du*seed.x+rows.dv*seed.y;
        return {cross(rows.lever,b),b};
    }
}
