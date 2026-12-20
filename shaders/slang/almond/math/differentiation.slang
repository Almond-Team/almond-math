import almond.math.numeric;

namespace almond
{
    // Passive model = (coefficient of z in W, constant W, viewport Y sign, pixel-center shift).
    [Differentiable]
    public float2 pixelXY(float3 p, float4 k, no_diff float4 model, no_diff float2 origin)
    {
        float w = p.z * model.x + model.y;
        return float2(p.x, p.y * model.z) * k.xy / w + k.zw + origin + model.w;
    }

    [Differentiable]
    public float pixelLoss(float3 p, float4 k, no_diff float4 model, no_diff float2 origin, no_diff float2 target)
    {
        float2 r = pixelXY(p, k, model, origin) - target;
        return .5f * (square(r.x) + square(r.y));
    }

    [Differentiable]
    public float2 pixelDirection(float3 p, no_diff float3 v, no_diff float4 k, no_diff float4 model, no_diff float2 origin)
    {
        DifferentialPair<float3> x = diffPair(p,v);
        DifferentialPair<float4> y = diffPair(k,float4(0));
        DifferentialPair<float2> r = fwd_diff(pixelXY)(x,y,model,origin);
        return r.d;
    }

    [Differentiable]
    public float lossDirection(float3 p, no_diff float3 v, no_diff float4 k, no_diff float4 model,
                               no_diff float2 origin, no_diff float2 target)
    {
        return fwd_diff(pixelLoss)(diffPair(p, v), diffPair(k, float4(0)), model, origin, target).d;
    }

    // Packed symmetric result (xx, xy, yy), with independent diagonal variances.
    [Differentiable]
    public float3 pixelCovariance(float3 p, float3 variance, no_diff float4 k, no_diff float4 model)
    {
        float w = p.z * model.x + model.y;
        float2 slope = k.xy * float2(1, model.z) / w;
        float2 depth = -slope * p.xy * model.x / w;
        return float3(square(slope.x) * variance.x + square(depth.x) * variance.z,
                      depth.x * depth.y * variance.z,
                      square(slope.y) * variance.y + square(depth.y) * variance.z);
    }
}
namespace almond
{
    [Differentiable]
    public float quotient(float x, float w) { return x / w; }

    public float2 pixelSecond(float3 p, float3 u, float3 v, float4 k, float4 model)
    {
        float w = p.z*model.x+model.y;
        let z = diffPair(diffPair(w,u.z*model.x),diffPair(v.z*model.x,0.f));
        let x = diffPair(diffPair(p.x,u.x),diffPair(v.x,0.f));
        let y = diffPair(diffPair(p.y,u.y),diffPair(v.y,0.f));
        float a = fwd_diff(fwd_diff(quotient))(x,z).d.d;
        float b = fwd_diff(fwd_diff(quotient))(y,z).d.d;
        return float2(a*k.x,b*k.y*model.z);
    }
}
