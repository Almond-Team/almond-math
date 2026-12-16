import almond.math.numeric;
import almond.math.types;
import almond.math.linalg;

namespace almond
{
    public struct Affine<A,B> { public Linear<A,B,3,3> linear; public float3 translation; }
    public struct Rigid<A,B> { public Rotation<A,B> rotation; public float3 translation; }
    public struct Similarity<A,B> { public Rigid<A,B> rigid; public float factor; }
    public struct TRS<A,B> { public Rigid<A,B> rigid; public float3 factors; }
    public struct TSR<A,B> { public Rigid<A,B> rigid; public float3 factors; }
    public struct NormalMatrix<A,B> { public float3x3 m; }

    public Affine<A,B> fromRows<A,B>(float4 r,float4 s,float4 t)
    { return {{float3x3(r.xyz,s.xyz,t.xyz)},float3(r.w,s.w,t.w)}; }
    public Point3<B> transform<A,B>(Affine<A,B> a,Point3<A> p)
    { return {mul(a.linear.m,p.xyz)+a.translation}; }
    public Direction3<B> transform<A,B>(Affine<A,B> a,Direction3<A> v)
    { return {mul(a.linear.m,v.xyz)}; }
    public Tangent3<B> transform<A,B>(Affine<A,B> a,Tangent3<A> v)
    { return {mul(a.linear.m,v.xyz)}; }
    public Displacement3<B> transform<A,B>(Affine<A,B> a,Displacement3<A> v)
    { return {mul(a.linear.m,v.xyz)}; }
    public Velocity3<B> transform<A,B>(Affine<A,B> a,Velocity3<A> v)
    { return {mul(a.linear.m,v.xyz)}; }
    public Checked<NormalMatrix<A,B>> normalMatrix<A,B>(Affine<A,B> a)
    {
        let inv=inverse(a.linear);
        return {{transpose(inv.value.m)},inv.status};
    }
    public Normal3<B> transform<A,B>(NormalMatrix<A,B> a,Normal3<A> n)
    { return {mul(a.m,n.xyz)}; }

    public Affine<A,C> compose<A,B,C>(Affine<B,C> b,Affine<A,B> a)
    { return {compose(b.linear,a.linear),mul(b.linear.m,a.translation)+b.translation}; }
    public Affine<A,B> affine<A,B>(Rigid<A,B> a) { return {rotationMatrix(a.rotation),a.translation}; }
    public Checked<Affine<A,B>> affinity<A,B>(Similarity<A,B> a)
    {
        Affine<A,B> result=affine(a.rigid);
        if (!finite(a.factor) || !finite(maxAbs(a.rigid.translation))) return {result,Status.nonFinite};
        if (a.factor<=0) return {result,Status.invalid};
        result.linear.m*=a.factor;
        return {result,Status.ok};
    }
    public Affine<A,B> affine<A,B>(TRS<A,B> a)
    {
        Affine<A,B> result=affine(a.rigid);
        for(int i=0;i<3;++i) result.linear.m[i]*=a.factors;
        return result;
    }
    public Affine<A,B> affine<A,B>(TSR<A,B> a)
    {
        Affine<A,B> result=affine(a.rigid);
        for(int i=0;i<3;++i) result.linear.m[i]*=a.factors[i];
        return result;
    }
    public Checked<TRS<A,B>> decompose<A,B>(Affine<A,B> a,float tolerance=0.00000762939453125f)
    {
        TRS<A,B> result={{{float4(1,0,0,0)},a.translation},float3(0)};
        if (!finite(tolerance) || !finite(maxAbs(a.translation))) return {result,Status.nonFinite};
        if (tolerance<0 || tolerance>=1) return {result,Status.invalid};
        float3x3 axes=transpose(a.linear.m);
        int largest=0;
        for(int i=0;i<3;++i){
            let v=tryNormalize(axes[i]);
            if (v.status!=Status.ok) return {result,v.status==Status.zeroLength?Status.singular:v.status};
            result.factors[i]=norm(axes[i]);
            if(!finite(result.factors[i])) return {result,Status.outOfRange};
            if(result.factors[i]>result.factors[largest]) largest=i;
            axes[i]=v.value;
        }
        float d=determinant(axes);
        if(d==0) return {result,Status.singular};
        for(int j=0;j<3;++j) if(abs(dot(axes[j],axes[(j+1)%3]))>tolerance) return {result,Status.shear};
        if(d<0){
            axes[largest]=-axes[largest];
            result.factors[largest]=-result.factors[largest];
        }
        axes[1]=tryNormalize(axes[1]-axes[0]*dot(axes[0],axes[1])).value;
        axes[2]=cross(axes[0],axes[1]);
        let r=fromMatrix<A,B>({transpose(axes)});
        result.rigid.rotation=r.value;
        return {result,r.status};
    }
    public Checked<TRS<A,B>> interpolate<A,B>(TRS<A,B> a,TRS<A,B> b,float t,bool spherical)
    {
        let r=interpolateRotation(a.rigid.rotation,b.rigid.rotation,t,spherical);
        if(r.status!=Status.ok) return {a,r.status};
        if (!finite(maxAbs(a.rigid.translation)) || !finite(maxAbs(b.rigid.translation)) ||
            !finite(maxAbs(a.factors)) || !finite(maxAbs(b.factors))) return {a,Status.nonFinite};
        if(t==0) return {a,Status.ok};
        if(t==1) return {b,Status.ok};
        TRS<A,B> value={{r.value,lerp(a.rigid.translation,b.rigid.translation,t)},lerp(a.factors,b.factors,t)};
        if(!finite(maxAbs(value.rigid.translation)) || !finite(maxAbs(value.factors))) return {a,Status.outOfRange};
        return {value,Status.ok};
    }

    public Checked<Affine<A,B>> lbs4<A,B>(Affine<A,B> maps[4],float4 weights)
    {
        if(!finite(maxAbs(weights))) return {maps[0],Status.nonFinite};
        if(any(weights<0)) return {maps[0],Status.invalid};
        float s=maxAbs(weights);
        if(s==0) return {maps[0],Status.zeroWeight};
        weights/=s;
        weights/=dot(weights,float4(1));
        Affine<A,B> result={{(float3x3)0},float3(0)};
        for(int i=0;i<4;++i){
            if(!finite(maxAbs(maps[i].translation))) return {maps[0],Status.nonFinite};
            for(int j=0;j<3;++j) if(!finite(maxAbs(maps[i].linear.m[j]))) return {maps[0],Status.nonFinite};
            result.linear.m+=weights[i]*maps[i].linear.m;
            result.translation+=weights[i]*maps[i].translation;
        }
        if(!finite(maxAbs(result.translation))) return {result,Status.outOfRange};
        for(int j=0;j<3;++j) if(!finite(maxAbs(result.linear.m[j]))) return {result,Status.outOfRange};
        return {result,Status.ok};
    }
}
