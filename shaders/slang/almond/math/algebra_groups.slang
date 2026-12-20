import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.transforms;
namespace almond
{
    public struct Spin3<A,B> { public float4 wxyz; }
    public Spin3<A,C> compose<A,B,C>(Spin3<B,C> b, Spin3<A,B> a)
    {
        float4 q = hamilton({b.wxyz},{a.wxyz}).wxyz;
        return {q / length(q)};
    }
    public Rotation<A,B> projectRotation<A,B>(Spin3<A,B> q) { return {q.wxyz}; }
    public Direction3<B> rotate<A,B>(Spin3<A,B> q, Direction3<A> x)
    { return rotate(projectRotation(q),x); }
    public float4 spin4Action(Spin4Pair pair, float4 x)
    {
        return hamilton(hamilton({pair.left},{x}),{pair.right*float4(1,-1,-1,-1)}).wxyz;
    }
    public Rigid<A,C> compose<A,B,C>(Rigid<B,C> b, Rigid<A,B> a)
    {
        Direction3<B> t={a.translation};
        return {compose(b.rotation,a.rotation),rotate(b.rotation,t).xyz+b.translation};
    }
    public Point3<B> transform<A,B>(Rigid<A,B> g, Point3<A> p)
    {
        Direction3<A> d={p.xyz};
        return {rotate(g.rotation,d).xyz+g.translation};
    }
    public Direction3<B> transform<A,B>(Rigid<A,B> g, Direction3<A> d)
    { return rotate(g.rotation,d); }
    public Checked<Point3<B>> transform<A,B>(Similarity<A,B> g, Point3<A> p)
    {
        let map=affinity(g);
        if(map.status!=Status.ok) return {{float3(0)},map.status};
        return {transform(map.value,p),Status.ok};
    }
}
