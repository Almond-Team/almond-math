import almond.math.numeric;
import almond.math.types;

namespace almond
{
    public struct Vector<F,let N:int> { public vector<float,N> v; }
    public struct Linear<A,B,let R:int,let C:int> { public matrix<float,R,C> m; }

    public float maxAbs<let N:int>(vector<float,N> v)
    {
        float s=0.f;
        for(int i=0;i<N;++i) s=maximum(s,abs(v[i]));
        return s;
    }
    public float lengthSquared<let N:int>(vector<float,N> v) { return dot(v,v); }
    public float norm<let N:int>(vector<float,N> v)
    {
        float s=maxAbs(v);
        return (s==0 || !finite(s)) ? s : s*sqrt(dot(v/s,v/s));
    }
    public float distanceBetween<let N:int>(vector<float,N> a,vector<float,N> b) { return norm(a-b); }
    public Checked<vector<float,N>> tryNormalize<let N:int>(vector<float,N> v)
    {
        float s=maxAbs(v);
        if (!finite(s)) return {v,Status.nonFinite};
        if (s==0) return {v,Status.zeroLength};
        let u=v/s;
        return {u/sqrt(dot(u,u)),Status.ok};
    }
    public Vector<B,R> apply<A,B,let R:int,let C:int>(Linear<A,B,R,C> a,Vector<A,C> x)
    { return {mul(a.m,x.v)}; }
    public Linear<A,D,R,C> compose<A,B,D,let R:int,let K:int,let C:int>(Linear<B,D,R,K> b,Linear<A,B,K,C> a)
    { return {mul(b.m,a.m)}; }
    public Linear<B,A,C,R> transposed<A,B,let R:int,let C:int>(Linear<A,B,R,C> a)
    { return {transpose(a.m)}; }
    public Linear<A,B,R,C> componentProduct<A,B,let R:int,let C:int>(Linear<A,B,R,C> a,Linear<A,B,R,C> b)
    { return {a.m*b.m}; }
    public Linear<B,B,R,R> covariance<A,B,let R:int,let C:int>(Linear<A,B,R,C> a,Linear<A,A,C,C> sigma)
    { return compose(compose(a,sigma),transposed(a)); }

    public float normInf<let N:int>(matrix<float,N,N> a)
    {
        float n=0;
        for(int i=0;i<N;++i) {
            float s=0;
            for(int j=0;j<N;++j) s+=abs(a[i][j]);
            n=maximum(n,s);
        }
        return n;
    }

    // Gauss-Jordan with partial pivoting. The determinant is independent of the rcond decision.
    public Checked<matrix<float,N,N>> invert<let N:int>(matrix<float,N,N> a,float threshold,out float det)
    {
        det=0.f;
        if(!finite(threshold) || threshold<0 || threshold>1) return {a,Status.invalid};
        matrix<float,N,N> b;
        float scale=0;
        for(int i=0;i<N;++i) {
            scale=maximum(scale,maxAbs(a[i]));
            for(int j=0;j<N;++j) b[i][j]=i==j ? 1.f:0.f;
        }
        if(!finite(scale)) return {a,Status.nonFinite};
        if(scale==0) return {a,Status.singular};
        a=a/scale;
        float n=normInf(a);
        float product=1.f;
        for(int k=0;k<N;++k) {
            int p=k;
            for(int r=k+1;r<N;++r) if(abs(a[r][k])>abs(a[p][k])) p=r;
            if(a[p][k]==0.f) return {b,Status.singular};
            if(p!=k){
                let left=a[k]; a[k]=a[p]; a[p]=left;
                let right=b[k]; b[k]=b[p]; b[p]=right;
                product=-product;
            }
            float d=a[k][k];
            product*=d;
            a[k]/=d; b[k]/=d;
            for(int r=0;r<N;++r) if(r!=k){
                float factor=a[r][k];
                a[r]-=factor*a[k];
                b[r]-=factor*b[k];
            }
        }
        det=product;
        for(int k=0;k<N;++k) det*=scale;
        float rcond=(1.f/n)/normInf(b);
        if(threshold>0 && rcond<threshold) return {b,Status.illConditioned};
        b=b/scale;
        for(int r=0;r<N;++r) if(!finite(maxAbs(b[r]))) return {b,Status.outOfRange};
        return {b,Status.ok};
    }
    public Checked<Linear<B,A,N,N>> inverse<A,B,let N:int>(Linear<A,B,N,N> a,float threshold=0.f)
    {
        float d;
        let result=invert(a.m,threshold,d);
        return {{result.value},result.status};
    }
    public float detOf<A,B,let N:int>(Linear<A,B,N,N> a)
    {
        float d;
        let result=invert(a.m,0.f,d);
        return result.status==Status.nonFinite ? asfloat(0x7fc00000u) : d;
    }
    public Checked<Vector<A,N>> solve<A,B,let N:int>(Linear<A,B,N,N> a,Vector<B,N> b,float threshold=0.f)
    {
        if(!finite(maxAbs(b.v))) return {{b.v},Status.nonFinite};
        let inv=inverse(a,threshold);
        if(inv.status!=Status.ok) return {{b.v},inv.status};
        let result=apply(inv.value,b);
        return {result,finite(maxAbs(result.v)) ? Status.ok:Status.outOfRange};
    }

    public struct Quaternion { public float4 wxyz; }
    public struct Rotation<A,B> { public float4 wxyz; }
    public float4 canonical(float4 q)
    {
        for(int i=0;i<4;++i) if(q[i]!=0.f) return q[i]<0.f ? -q:q;
        return q;
    }
    public Quaternion hamilton(Quaternion a,Quaternion b)
    {
        float4 p=a.wxyz,q=b.wxyz;
        return {float4(p.x*q.x-dot(p.yzw,q.yzw),p.x*q.yzw+q.x*p.yzw+cross(p.yzw,q.yzw))};
    }
    public Checked<Rotation<A,B>> rotation<A,B>(Quaternion q,bool normalizeInput)
    {
        let v=tryNormalize(q.wxyz);
        if(v.status!=Status.ok) return {{q.wxyz},v.status};
        if(!normalizeInput && abs(norm(q.wxyz)-1.f)>0.00000762939453125f) return {{q.wxyz},Status.notUnit};
        return {{v.value},Status.ok};
    }
    public Checked<Rotation<A,A>> axisAngle<A>(Direction3<A> axis,float theta)
    {
        let u=tryNormalize(axis.xyz);
        if(u.status!=Status.ok || !finite(theta))
            return {{float4(1,0,0,0)},finite(theta)?u.status:Status.nonFinite};
        float2 sc=sineCosine(theta*.5f);
        return rotation<A,A>({float4(sc.y,u.value*sc.x)},true);
    }
    public float4 toAxisAngle<A,B>(Rotation<A,B> r)
    {
        float4 q=canonical(r.wxyz);
        float s=norm(q.yzw);
        return s==0 ? float4(1,0,0,0) : float4(q.yzw/s,2.f*atan2(s,q.x));
    }
    public Rotation<A,C> compose<A,B,C>(Rotation<B,C> b,Rotation<A,B> a)
    { return rotation<A,C>(hamilton({b.wxyz},{a.wxyz}),true).value; }
    public Rotation<B,A> reverseRotation<A,B>(Rotation<A,B> a) { return {a.wxyz*float4(1,-1,-1,-1)}; }
    public Direction3<B> rotate<A,B>(Rotation<A,B> a,Direction3<A> v)
    {
        float3 u=a.wxyz.yzw;
        return {v.xyz+2.f*cross(u,cross(u,v.xyz)+a.wxyz.x*v.xyz)};
    }
    public Linear<A,B,3,3> rotationMatrix<A,B>(Rotation<A,B> a)
    {
        float3x3 rows;
        for(int i=0;i<3;++i){
            Direction3<A> v={float3(0)}; v.xyz[i]=1;
            rows[i]=rotate(a,v).xyz;
        }
        return {transpose(rows)};
    }
    public Checked<Rotation<A,B>> fromMatrix<A,B>(Linear<A,B,3,3> a)
    {
        float3x3 m=a.m;
        float3x3 gram=mul(transpose(m),m);
        float4 q=float4(1,0,0,0);
        for(int i=0;i<3;++i){
            if(!finite(maxAbs(m[i]))) return {{q},Status.nonFinite};
            gram[i][i]-=1.f;
            if(maxAbs(gram[i])>0.00000762939453125f) return {{q},Status.invalid};
        }
        if(determinant(m)<=0) return {{q},Status.invalid};
        float t=m[0][0]+m[1][1]+m[2][2];
        if(t>0) q=float4(1+t,m[2][1]-m[1][2],m[0][2]-m[2][0],m[1][0]-m[0][1]);
        else {
            int i=m[1][1]>m[0][0]?1:0;
            if(m[2][2]>m[i][i]) i=2;
            int j=(i+1)%3,k=(i+2)%3;
            q[0]=m[k][j]-m[j][k];
            q[i+1]=1.f+m[i][i]-m[j][j]-m[k][k];
            q[j+1]=m[j][i]+m[i][j];
            q[k+1]=m[k][i]+m[i][k];
        }
        return rotation<A,B>({q},true);
    }
    public Checked<Rotation<A,B>> interpolateRotation<A,B>(Rotation<A,B> a,Rotation<A,B> b,float t,bool spherical)
    {
        if(!finite(t)) return {a,Status.nonFinite};
        if(t<0 || t>1) return {a,Status.invalid};
        float4 l=canonical(a.wxyz), r=canonical(b.wxyz);
        float d=dot(l,r);
        if(d<0) r=-r;
        float4 q=lerp(l,r,t);
        if(spherical && abs(d)<1.f-0.00000095367431640625f){
            float angle=acos(abs(d));
            q=sin((1.f-t)*angle)*l+sin(t*angle)*r;
        }
        return rotation<A,B>({q},true);
    }
    public Checked<Rotation<A,B>> nlerp<A,B>(Rotation<A,B> a,Rotation<A,B> b,float t)
    {return interpolateRotation(a,b,t,false);}
    public Checked<Rotation<A,B>> slerp<A,B>(Rotation<A,B> a,Rotation<A,B> b,float t)
    {return interpolateRotation(a,b,t,true);}
}
