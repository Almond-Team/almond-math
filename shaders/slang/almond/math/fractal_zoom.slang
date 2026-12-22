import almond.math.fractal_complex;

namespace almond
{
    public float2 zoomCorrection(float2 anchor, float2 dz, float2 dc)
    {
        return fractalMul(2*anchor+dz,dz)+dc;
    }
    public bool zoomRepresentable(float2 z)
    {
        uint2 bits=asuint(z)&0x7fffffffu;
        return all(isfinite(z)) && all((bits==0u)|(bits>=0x00800000u));
    }
}
