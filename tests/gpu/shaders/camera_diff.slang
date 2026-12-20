import almond.math.numeric;
import almond.math.types;
import almond.math.camera;
import almond.math.differentiation;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) { return asfloat(inputs[i]); }
float3 get3(uint i) { return float3(get(i), get(i+1), get(i+2)); }
void put(uint i, float x) { outputs[i] = asuint(x); }
void put2(uint i, float2 v) { put(i,v.x); put(i+1,v.y); }
void put3(uint i, float3 v) { put2(i,v.xy); put(i+2,v.z); }

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    uint a = 20 * id.x, b = 44 * id.x, flags = inputs[a];
    ClipConvention c = {(flags&1)!=0, (flags&2)!=0, (flags&4)!=0};
    bool down = (flags&8)!=0, integral = (flags&16)!=0, ortho = (flags&32)!=0;
    Viewport vp = {float2(10,20), float2(get(a+19),4), down};
    float3 p = get3(a+1), v = get3(a+8), sigma = get3(a+13), delta = get3(a+16);
    float4 k = float4(get3(a+4),get(a+7));
    float2 target = float2(get(a+11),get(a+12));
    Status status = validateViewport(vp);
    float3 screen = 0;
    if (status == Status.ok)
    {
        let proj = ortho ? projection(float4(-1,1,-.5f,.5f), float2(3,6), c, false) :
                           intrinsics(k.xy,k.zw,vp,integral,float2(3,6),c);
        status = proj.status;
        if (status == Status.ok)
        {
            let value = project(proj.value,p,vp);
            screen = value.value;
            status = value.status;
        }
    }
    outputs[b] = uint(status);
    outputs[b+1] = uint(status);
    if (status != Status.ok) return;
    if (ortho) k = float4(2,4,2,2);
    float4 model = float4(ortho ? 0.f : (c.leftHanded ? 1.f : -1.f),ortho ? 1.f : 0.f,
                          down ? -1.f : 1.f, integral && !ortho ? .5f : 0.f);
    put(b+42, screen.z);
    put(b+43, screen.x);
    if (!all(isfinite(v)) || !all(isfinite(sigma)) || !all(isfinite(delta)) || !all(isfinite(target)))
    {
        outputs[b+1] = uint(Status.nonFinite);
        return;
    }
    let jv = fwd_diff(pixelXY)(diffPair(p,v),diffPair(k,float4(0)),model,vp.origin);
    put2(b+2,jv.p);
    [ForceUnroll] for (int i=0;i<3;++i)
    {
        float3 e = 0; e[i] = 1;
        put2(b+4+2*i,pixelDirection(p,e,k,model,vp.origin));
    }
    [ForceUnroll] for (int j=0;j<4;++j)
    {
        float4 e = 0; e[j] = 1;
        put2(b+10+2*j,fwd_diff(pixelXY)(diffPair(p,float3(0)),diffPair(k,e),model,vp.origin).d);
    }
    put2(b+18,jv.d);
    float2 seed = float2(2,-1);
    var dp = diffPair(p,float3(0));
    var dk = diffPair(k,float4(0));
    bwd_diff(pixelXY)(dp,dk,model,vp.origin,seed);
    put3(b+20,dp.d);
    put2(b+23,dk.d.xy);
    put2(b+25,dk.d.zw);
    put(b+27,dot(dp.d,v));
    put2(b+28,pixelSecond(p,v,v,k,model));
    var h = diffPair(p,float3(0));
    bwd_diff(lossDirection)(h,v,k,model,vp.origin,target,1.f);
    put3(b+30,h.d);
    let cov = fwd_diff(pixelCovariance)(diffPair(p,v),diffPair(sigma,delta),k,model);
    put3(b+33,cov.p);
    put3(b+36,cov.d);
    put(b+39,pixelLoss(p,k,model,vp.origin,target));
    put(b+40,fwd_diff(square)(diffPair(p.x,v.x)).d);
    put(b+41,dot(jv.d,seed));
    for (uint j=2;j<42;++j)
        if (!isfinite(asfloat(outputs[b+j]))) outputs[b+1] = uint(Status.outOfRange);
}
