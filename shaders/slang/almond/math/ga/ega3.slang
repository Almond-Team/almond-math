import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;

namespace almond.ega3
{
    public struct Vector3 { public float3 xyz; }
    public struct Bivector { public float3 e12_13_23; }
    public struct Even { public float4 s12_13_23; }
    public struct Rotor { public Even even; }

    public Bivector wedge(Vector3 a,Vector3 b)
    {
        float3 c=cross(a.xyz,b.xyz);
        return {float3(c.z,-c.y,c.x)};
    }
    public Even product(Vector3 a,Vector3 b)
    {return {float4(dot(a.xyz,b.xyz),wedge(a,b).e12_13_23)};}
    public float wedge(Vector3 a,Bivector b)
    {return dot(a.xyz,b.e12_13_23.zyx*float3(1,-1,1));}
    public Checked<bool> incident(Vector3 a,Bivector plane,float tolerance=0.f)
    {
        if(!finite(maxAbs(a.xyz)) || !finite(maxAbs(plane.e12_13_23)) || !finite(tolerance)) return {false,Status.nonFinite};
        if(maxAbs(plane.e12_13_23)==0) return {false,Status.degenerate};
        if(tolerance<0) return {false,Status.invalid};
        return {abs(wedge(a,plane))<=tolerance*norm(plane.e12_13_23),Status.ok};
    }
    public Checked<Rotor> rotor(Even v,bool normalizeInput)
    {
        let q=tryNormalize(v.s12_13_23);
        if(q.status!=Status.ok) return {{v},q.status};
        if(!normalizeInput && abs(norm(v.s12_13_23)-1.f)>0.00000762939453125f) return {{v},Status.notUnit};
        return {{{q.value}},Status.ok};
    }
    public Quaternion quaternion(Rotor r)
    {return {r.even.s12_13_23.xwzy*float4(1,-1,1,-1)};}
    public Checked<Rotor> fromQuaternion(Quaternion q,bool normalizeInput)
    {return rotor({q.wxyz.xwzy*float4(1,-1,1,-1)},normalizeInput);}
    public Rotor reverse(Rotor r){return {{r.even.s12_13_23*float4(1,-1,-1,-1)}};}
    public Rotor compose(Rotor after,Rotor before)
    {return fromQuaternion(hamilton(quaternion(after),quaternion(before)),true).value;}
    public Vector3 apply(Rotor r,Vector3 v)
    {
        let q=quaternion(r);
        float3 u=q.wxyz.yzw;
        return {v.xyz+2.f*cross(u,cross(u,v.xyz)+q.wxyz.x*v.xyz)};
    }
}
