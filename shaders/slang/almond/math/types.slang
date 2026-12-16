namespace almond
{
    public enum Status : uint
    {
        ok, nonFinite, invalid, zeroLength, degenerate, singular, shear, illConditioned,
        outOfRange, zeroWeight, atInfinity, totalInternalReflection, zeroDivisor, uncertain, notUnit
    }

    public struct Checked<T>
    {
        public T value;
        public Status status;
    }

    public struct Point3<F> { public float3 xyz; }
    public struct Direction3<F> { public float3 xyz; }
    public struct Displacement3<F> { public float3 xyz; }
    public struct Velocity3<F> { public float3 xyz; }
    public struct Normal3<F> { public float3 xyz; }
    public struct Tangent3<F> { public float3 xyz; }
}
