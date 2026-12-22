namespace almond::math::gs
{
    public static const uint schemaVersion=1;
    public struct Covariance3 { public float xx,xy,xz,yy,yz,zz; }
    public struct Covariance2 { public float xx,xy,yy; }

    // The following records have independent strides, so visibility never
    // requires loading the full SH or gradient record.
    public struct Identity { public uint version,id,generation,active; }
    public struct Disc { public float4 centerAlpha, tangentU, tangentV; }
    public struct Motion { public float4 velocityDuration, omegaTime; }
    public struct Appearance { public float4 modes[12]; }
    public struct Gradient { public float4 centerAlpha, factor[3]; }
    public struct Factor4 { public float4x4 factor; }
    public struct Conditional
    {
        public float4x4 crossRows; // first three logical rows, time then direction
        public float4x4 conditions;
    }
    public struct Projected
    {
        public Covariance2 covariance;
        public float depth;
        public float4 centerPeak;
    }
    public struct Particle
    {
        public Identity key;
        public float4 centerAlpha;
        public float4 velocityTime;
        public float4 dc;
    }
    public struct Sample
    {
        public Identity key;
        public float4 centerAlpha;
        public float4 dc;
    }
    public struct ViewSample
    {
        public Identity key;
        public float4 pixelDepthAlpha;
        public float4 premultiplied;
    }
    public bool matches(Identity key,uint id,uint generation)
    {
        return key.version==schemaVersion && key.id==id && key.generation==generation && key.active!=0;
    }
}
