import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;
import almond.math.transforms;
import almond.math.camera;

namespace almond
{
    public struct TangentFrame { public float3 n,t,b; public float signUV; }
    public Checked<TangentFrame> tangentFrame<A,B>(Affine<A,B> a,Normal3<A> normal,Tangent3<A> tangent,float uv)
    {
        TangentFrame frame={float3(0),float3(0),float3(0),0};
        if(!finite(uv)) return {frame,Status.nonFinite};
        if(abs(uv)!=1) return {frame,Status.invalid};
        let nm=normalMatrix(a);
        if(nm.status!=Status.ok) return {frame,nm.status};
        let n=tryNormalize(transform(nm.value,normal).xyz);
        if(n.status!=Status.ok) return {frame,n.status};
        let v=tryNormalize(transform(a,tangent).xyz);
        if(v.status!=Status.ok) return {frame,v.status};
        float3 t=v.value-n.value*dot(v.value,n.value);
        if(norm(t)<=1e-6f) return {frame,Status.degenerate};
        frame.t=tryNormalize(t).value;
        frame.n=n.value;
        frame.signUV=uv*sign(determinant(a.linear.m));
        if(frame.signUV==0) return {frame,Status.singular};
        frame.b=frame.signUV*cross(frame.n,frame.t);
        return {frame,Status.ok};
    }
    public struct Box { public float3 lo,hi; public bool empty; }
    public Box emptyBox(){return {float3(0),float3(0),true};}
    public Box unite(Box a,Box b)
    {
        if(a.empty) return b;
        if(b.empty) return a;
        return {min(a.lo,b.lo),max(a.hi,b.hi),false};
    }
    public bool contains(Box b,float3 p){return !b.empty && all(p>=b.lo) && all(p<=b.hi);}
    public Box bounds<A,B>(Affine<A,B> a,Box b)
    {
        if(b.empty) return b;
        float3 lo=a.translation,hi=lo;
        for(int i=0;i<3;++i){
            float3 x=a.linear.m[i]*b.lo, y=a.linear.m[i]*b.hi;
            lo[i]+=dot(min(x,y),float3(1));
            hi[i]+=dot(max(x,y),float3(1));
        }
        return {lo,hi,false};
    }
    public struct Closest<let N:int> { public vector<float,N> point; public float parameter, distance, squared; }
    public Checked<Closest<3>> closestBox(float3 p,Box b)
    {
        if(b.empty) return {{p,0,0,0},Status.invalid};
        float3 q=clamp(p,b.lo,b.hi);
        return {{q,0,norm(p-q),dot(p-q,p-q)},Status.ok};
    }
    public Checked<Closest<3>> closestPlane(float3 p,float4 plane)
    {
        let n=tryNormalize(plane.xyz);
        if(n.status!=Status.ok) return {{p,0,0,0},n.status};
        float d=dot(p,n.value)+plane.w/norm(plane.xyz);
        return {{p-d*n.value,d,abs(d),d*d},finite(d)?Status.ok:Status.nonFinite};
    }
    public Closest<N> closestSegment<let N:int>(vector<float,N> p,vector<float,N> a,vector<float,N> b)
    {
        let d=b-a;
        float l=norm(d);
        float t=l==0?0.f:saturate(dot(p-a,d/l)/l);
        let q=a+t*d;
        return {q,t,norm(p-q),dot(p-q,p-q)};
    }

    public struct FrustumPlanes { public float4 planes[6]; }
    public enum Visibility { outside, boundary, inside }
    public FrustumPlanes extractPlanes(float4x4 vp,ClipConvention c)
    {
        FrustumPlanes f;
        f.planes[0]=vp[3]+vp[0]; f.planes[1]=vp[3]-vp[0];
        f.planes[2]=vp[3]+vp[1]; f.planes[3]=vp[3]-vp[1];
        f.planes[c.reverseZ?5:4]=c.negativeOneToOne?vp[3]+vp[2]:vp[2];
        f.planes[c.reverseZ?4:5]=vp[3]-vp[2];
        return f;
    }
    public Visibility classify(FrustumPlanes f,float3 center,float radius,float3 extents)
    {
        bool boundary=false;
        for(int i=0;i<6;++i) {
            float4 p=f.planes[i];
            float reach=norm(p.xyz)*radius+dot(abs(p.xyz),extents);
            float d=dot(p,float4(center,1));
            float eps=1e-6f*(dot(abs(p),float4(abs(center),1))+reach);
            if(d < -reach-eps) return Visibility.outside;
            if(d <= reach+eps) boundary=true;
        }
        return boundary?Visibility.boundary:Visibility.inside;
    }
    public Visibility classify(FrustumPlanes f,Box b)
    {return b.empty?Visibility.outside:classify(f,(b.lo+b.hi)*.5f,0,(b.hi-b.lo)*.5f);}

    public enum Relation { miss, hit, parallel, coplanar, degenerate, uncertain, nonFinite }
    public enum Cull { none, back, front }
    public struct Hit { public Relation relation; public float t,end; public float3 barycentric; }
    Hit emptyHit(Relation r) {return {r,0,0,float3(0)};}
    public Hit rayBox(float3 o,float3 d,Box b)
    {
        if(!finite(maxAbs(o)) || !finite(maxAbs(d))) return emptyHit(Relation.nonFinite);
        if(b.empty) return emptyHit(Relation.miss);
        if(maxAbs(d)==0) return emptyHit(Relation.degenerate);
        float left=0,right=asfloat(0x7f800000u);
        for(int i=0;i<3;++i){
            if(d[i]==0){
                if(o[i]<b.lo[i] || o[i]>b.hi[i]) return emptyHit(Relation.miss);
            } else {
                float x=(b.lo[i]-o[i])/d[i],y=(b.hi[i]-o[i])/d[i];
                left=max(left,min(x,y));
                right=min(right,max(x,y));
            }
        }
        if(left>right) return emptyHit(Relation.miss);
        return {Relation.hit,left,right,float3(0)};
    }
    public Hit linePlane(float3 o,float3 d,float4 p,bool ray)
    {
        if(!finite(maxAbs(o)) || !finite(maxAbs(d)) || !finite(maxAbs(p))) return emptyHit(Relation.nonFinite);
        if(maxAbs(p.xyz)==0 || maxAbs(d)==0) return emptyHit(Relation.degenerate);
        float k=dot(d,p.xyz),v=dot(float4(o,1),p);
        if(k==0) return emptyHit(v==0?Relation.coplanar:Relation.parallel);
        float t=-v/k;
        if(!finite(t)) return emptyHit(Relation.uncertain);
        if(ray && t<0) return emptyHit(Relation.miss);
        return {Relation.hit,t,t,float3(0)};
    }

    // Evaluate each edge independently to retain exact structural zeros.
    struct Triple { float value; bool uncertain; }
    Triple triple(float3 a,float3 b,float3 c)
    {
        float3 p=a*b.yzx*c.zxy, q=a*b.zxy*c.yzx;
        precise float v=dot(p-q,float3(1));
        float bound=dot(abs(p)+abs(q),float3(1));
        bool underflow=any((a!=0) & (b.yzx!=0) & (c.zxy!=0) & (abs(p)<0x1p-126f)) ||
                       any((a!=0) & (b.zxy!=0) & (c.yzx!=0) & (abs(q)<0x1p-126f));
        return {v,underflow || !finite(bound) || (bound>0 && abs(v)<=bound*0.000004f)};
    }
    public Hit rayTriangle(float3 o,float3 d,float3 a,float3 b,float3 c,Cull cull,bool closed)
    {
        if(!finite(maxAbs(o)) || !finite(maxAbs(d)) || !finite(maxAbs(a)) || !finite(maxAbs(b)) ||
           !finite(maxAbs(c))) return emptyHit(Relation.nonFinite);
        if(maxAbs(d)==0 || all(a==b) || all(a==c) || all(b==c)) return emptyHit(Relation.degenerate);
        let det=triple(b-a,d,c-a);
        let t=triple(c-a,o-a,b-a);
        if(det.uncertain || t.uncertain) return emptyHit(Relation.uncertain);
        if(det.value==0){
            if(all(cross(b-a,c-a)==0)) return emptyHit(Relation.uncertain);
            return emptyHit(t.value==0 ? Relation.coplanar:Relation.parallel);
        }
        if((cull==Cull.back && det.value<0) || (cull==Cull.front && det.value>0)) return emptyHit(Relation.miss);
        let x=triple(b-o,d,c-o);
        let y=triple(c-o,d,a-o);
        let z=triple(a-o,d,b-o);
        if(x.uncertain || y.uncertain || z.uncertain) return emptyHit(Relation.uncertain);
        float3 bary=float3(x.value,y.value,z.value)/det.value;
        float distance=t.value/det.value;
        if(!finite(distance) || !finite(maxAbs(bary))) return emptyHit(Relation.uncertain);
        if(distance<0 || any(bary<0) || (!closed && any(bary==0))) return emptyHit(Relation.miss);
        return {Relation.hit,distance,distance,bary};
    }
    public struct Pick { public uint id; public float distance; public bool found,needsRefinement; }
    public Pick emptyPick(){return {0,0,false,false};}
    public Pick consider(Pick best,Hit h,uint id,float localUnitsPerWorldUnit)
    {
        if(best.needsRefinement) return best;
        if(h.relation==Relation.uncertain || h.relation==Relation.nonFinite ||
           !finite(localUnitsPerWorldUnit) || localUnitsPerWorldUnit<=0) return {id,0,false,true};
        if(h.relation!=Relation.hit || h.t<0) return best;
        float d=h.t/localUnitsPerWorldUnit;
        if(!finite(d)) return {id,0,false,true};
        if(!best.found || d<best.distance || (d==best.distance && id<best.id)) return {id,d,true,false};
        return best;
    }
}
