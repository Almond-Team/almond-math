import almond.math.types;
import almond.math.harmonics;
import almond.math.packing;

namespace almond::math::gs
{
    [Differentiable]
    public float2 harmonic(float dt,float period,no_diff uint k)
    {
        float x=6.283185307179586f*float(k)*dt/period;
        return float2(cos(x),sin(x));
    }
    [Differentiable]
    public float4 temporalBand(float4 dc,float4 cosine,float4 sine,float2 phase)
    {
        return dc+phase.x*cosine+phase.y*sine;
    }
    public float4 expandBand(uint2 packed)
    {
        return float4(unpackHalf2x16(packed.x),unpackHalf2x16(packed.y));
    }
    [Differentiable]
    public float channel(float3 direction,float4 c0,float4 c1,float4 c2,float4 c3)
    {
        return shValue(direction,c0,c1,c2,c3);
    }
    // RGB preweighted, W is remaining transmittance.
    [Differentiable]
    public float4 composeOrdered(float4 front,float4 back)
    {
        return float4(front.xyz+front.w*back.xyz,front.w*back.w);
    }
    [Differentiable]
    public float4 layer(float3 color,float alpha)
    {
        return float4(color*alpha,1-alpha);
    }
    public struct Depth
    {
        public float weighted, mass, median;
        public bool crossed;
    }
    public Depth accumulateDepth(Depth previous,float transmission,float alpha,float z)
    {
        float contribution=transmission*alpha;
        previous.weighted+=contribution*z;
        previous.mass+=contribution;
        if(!previous.crossed && transmission*(1-alpha)<=.5f)
        {
            previous.median=z;
            previous.crossed=true;
        }
        return previous;
    }
    public Checked<float> expectedDepth(Depth depth)
    {
        if(depth.mass==0) return {0.f,Status.zeroWeight};
        return {depth.weighted/depth.mass,Status.ok};
    }
}
