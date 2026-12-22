import almond.math.gaussian;
import almond.math.gaussian_conditioning;
import almond.math.gs.projection;
import almond.math.gs.motion;
import almond.math.gs.appearance;

using namespace almond::math::gs;
[[vk::binding(0,0)]] StructuredBuffer<float4> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> outputs;
struct Params { uint count; }
[[vk::push_constant]] Params params;

// Every branch is fixed by the test. The differential never crosses an
// ordering, visibility or support boundary.
[Differentiable]
float measured(float4 x,no_diff uint operation)
{
    if(operation==0)
    {
        float3x3 a=principalFactor(float4(1,0,0,x.z),float3(x.y,0,0));
        float3x3 shape=mul(a,transpose(a));
        float3 c=ewa(float3(.25f,.5f,3.f+x.w),shape,float2(4,5));
        return sigmoid(x.x)*weight(conic(c),float2(.75f,.5f));
    }
    if(operation==1 || operation==2)
    {
        Joint joint;
        joint.xx=float3x3(2,0,0,0,1,0,0,0,1);
        joint.xu=float3x4(x.z,.25f,0,0,0,0,0,0,0,0,0,0);
        joint.uu=float4x4(1,x.w,0,0,x.w,1,0,0,0,0,1,0,0,0,0,1);
        let prepared=prepare(joint);
        float4 delta=float4(x.x,x.y,.25f,-.5f);
        Section s;
        if(operation==1) s=section(prepared,float3(0),delta);
        else s=directionSlice(prepared,timeSlice(prepared,float3(0),x.x),delta.yzw);
        return s.center.x+prepared.residual[0][0]+exp(logVisibility(s.squared,float2(1),Alpha.joint));
    }
    if(operation==3)
    {
        float4 band=temporalBand(float4(x.y,0,.25f,0),float4(.5f,0,0,0),float4(0),harmonic(x.x,2.f,1));
        float c=channel(float3(1,x.z,2),band,0.f,0.f,0.f);
        return composeOrdered(layer(float3(c),sigmoid(x.w)),layer(float3(.75f),.5f)).x;
    }
    if(operation==4 || operation==5)
    {
        // Explicit stop-gradient on the Bézier weights only.
        float3 w=bezierWeights(x.x,x.y);
        if(operation==5)w=detach(w);
        float3 v=float3(0,0,x.z+w.y);
        float3 p=movePivot(float3(1,0,2),0.f,float3(0,0,x.w),v,x.x);
        return (p.y+p.z)*visibility(x.x,x.y);
    }
    if(operation==6)
    {
        float3 hit=diskHit(float3(-x.x,-x.y,-3),float3(.125f,0,1),
                           float3(1,0,x.z),float3(x.w,1,0));
        return hit.z*exp(-.5f*dot(hit.xy,hit.xy));
    }
    if(operation==7)
    {
        float3 q=refineDiagonal(float3(1),x.xyz,true);
        return atTime(q,x.yzx,0.f,0.f,x.w).z;
    }
    // Calibration, camera pose and a full symmetric covariance seed.
    float3x3 c=symmetric(float3(2,x.x,0),float3(1,0,1));
    float3 p=movePivot(float3(.5f,.5f,2),0.f,float3(0,x.y,0),0.f,1.f);
    float3 f=ewa(p,c,float2(3+x.z,4+x.w));
    return f.x+2*f.y-f.z;
}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count) return;
    float4 x=inputs[i];
    float4 v=float4(.125f,.5f,-.25f,.375f);
    let forward=fwd_diff(measured)(diffPair(x,v),i);
    var reverse=diffPair(x,float4(0));
    bwd_diff(measured)(reverse,i,1.f);
    outputs[i*2]=float4(forward.p,forward.d,dot(reverse.d,v),0);
    outputs[i*2+1]=reverse.d;
}
