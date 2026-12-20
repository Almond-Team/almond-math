import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;

namespace almond
{
    // Both supported layouts use element strides, with i,j,k as the logical axes.
    public uint tensorOffset(Tensor234 t, uint3 ijk)
    {
        return ijk.x*t.stridesCapacity.x + ijk.y*t.stridesCapacity.y + ijk.z*t.stridesCapacity.z;
    }
    public Status tensorStatus(Tensor234 t)
    {
        uint3 s = t.stridesCapacity.xyz;
        if (!all(s==uint3(16,5,1)) && !all(s==uint3(1,3,9))) return Status.invalid;
        return (t.stridesCapacity.w > 36 || tensorOffset(t,uint3(1,2,3)) >= t.stridesCapacity.w)
            ? Status.outOfRange : Status.ok;
    }
    // Read one entry of the permuted (k,i,j) view without allocating a dense copy.
    public Checked<float> permute423(Tensor234 t, uint3 kij)
    {
        Status status = tensorStatus(t);
        if (status != Status.ok) return {0.f,status};
        if (any(kij >= uint3(4,2,3))) return {0.f,Status.outOfRange};
        return {t.values[tensorOffset(t,kij.yzx)],Status.ok};
    }
    public Checked<float> contractMiddle(Tensor234 t, uint2 ik, float3 weights)
    {
        Status status = tensorStatus(t);
        if (status != Status.ok) return {0.f,status};
        if (any(ik >= uint2(2,4))) return {0.f,Status.outOfRange};
        float result=0;
        for(uint j=0;j<3;++j) result+=t.values[tensorOffset(t,uint3(ik.x,j,ik.y))]*weights[j];
        return {result,Status.ok};
    }
    public struct Area3<F> { public float3 xy_xz_yz; }
    public Area3<B> exteriorSquare<A,B>(Linear<A,B,3,3> m, Area3<A> x)
    {
        float3 y=0;
        for (int j=1;j<3;++j) for (int i=0;i<j;++i)
            for (int s=1;s<3;++s) for (int r=0;r<s;++r)
                y[r+s-1]+=(m.m[r][i]*m.m[s][j]-m.m[r][j]*m.m[s][i])*x.xy_xz_yz[i+j-1];
        return {y};
    }
    public struct OrthonormalPlane<F> { public float3 origin; public float3 u; public float3 v; }
    public Point3<F> projectPlane<F>(OrthonormalPlane<F> plane,Point3<F> p)
    {
        float3 d=p.xyz-plane.origin;
        return {plane.origin+dot(d,plane.u)*plane.u+dot(d,plane.v)*plane.v};
    }
}
