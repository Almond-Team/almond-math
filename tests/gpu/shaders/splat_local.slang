import almond.math.types;
import almond.math.algebra_types;
import almond.math.gaussian;
import almond.math.gaussian_conditioning;
import almond.math.gs.motion;
import almond.math.gs.projection;
import almond.math.gs.appearance;
import almond.math.gs.records;

using namespace almond;
using namespace almond::math::gs;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; }
[[vk::push_constant]] Params params;
float get(uint n){return asfloat(inputs[n]);}
float4 row(uint a){return float4(get(a),get(a+1),get(a+2),get(a+3));}
float4x4 mat(uint a){return float4x4(row(a),row(a+4),row(a+8),row(a+12));}
void put(uint i,float value){outputs[i]=asuint(value);}
void write4(uint i,float4 v){put(i,v.x);put(i+1,v.y);put(i+2,v.z);put(i+3,v.w);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count) return;
    uint a=tid.x*96,b=tid.x*88;
    float4 center=row(a),delta=row(a+4),scale=row(a+8),rotation=row(a+12);
    float4 options=row(a+16);
    float4x4 crossRows=mat(a+20),condition=mat(a+36);
    float3x3 factor=principalFactor(rotation,scale.xyz);
    float3x3 xx=mul(factor,transpose(factor));
    Joint joint={xx,float3x4(crossRows[0],crossRows[1],crossRows[2]),condition};
    Prepared prepared=prepare(joint);
    float3 refined=center.xyz+row(a+52).xyz;
    Section direct=section(prepared,refined,delta);
    Section partial=directionSlice(prepared,timeSlice(prepared,refined,delta.x),delta.yzw);
    float4x4 cpuD=mat(a+56),cpuL=mat(a+72);
    Prepared cpu;
    cpu.lower=cpuL;
    cpu.whitened=float3x4(cpuD[0],cpuD[1],cpuD[2]);
    cpu.directionLower=float3x3(get(a+32),0,0,0,get(a+33),0,0,0,get(a+34));
    cpu.residual=float3x3(get(a+68),0,0,0,get(a+69),0,0,0,get(a+70));
    Section cached=section(cpu,refined,delta);
    Alpha profile=Alpha(inputs[a+88]);
    uint id=inputs[a+89];
    float alpha=sigmoid(center.w)*exp(logVisibility(direct.squared,options.xy,profile));
    float3 p=direct.center;
    float3x3 s=prepared.residual;
    float3 cov=ewa(p,s,float2(8,6));
    let f=filter(cov,.25f,true);
    float2 deltaPixel=float2(.5f,-.25f);
    float2 extent=halfExtent(f.value.covariance,alpha*f.value.peak,.001f);
    float w=weight(f.value.inverse,deltaPixel);
    float2 peak=rayPeak(-p,float3(.125f,0,1),float2(0,100));
    float3 u=float3(1,0,.25f), v=float3(.5f,1,0);
    let disk=intersectDisk(-p,float3(.125f,0,1),u,v);
    float dw=exp(-.5f*dot(disk.value.xy,disk.value.xy));
    float4 phaseBand=temporalBand(expandBand(uint2(inputs[a+90],inputs[a+91])),float4(.5f,0,0,0),
                                    float4(.25f,0,0,0),harmonic(options.z,2.f,1));
    float color=channel(float3(0,0,1),phaseBand,float4(0,0,.125f,0),0.f,float4(.25f,0,0,0));
    float4 layers=composeOrdered(layer(float3(color,1,.5f),alpha*w),layer(float3(.25f,0,1),.7f));
    Depth depth={0,0,0,false};
    depth=accumulateDepth(depth,1,alpha*w,p.z);
    depth=accumulateDepth(depth,1-alpha*w,.7f,p.z+1);
    float2 points[7];
    for(uint k=0;k<7;++k)
    {
        float3 x=p;
        if(k>0) x[(k-1)/2]+=(k%2==1?1.f:-1.f)*.5f;
        points[k]=float2(8,6)*x.xy/x.z;
    }
    let ut=sigmaMoments(points,.5f,2.f,1.f,0.f);
    float4x4 spin=spinFactor({rotation/length(rotation),float4(1,0,0,0)},float4(1,2,3,4));
    float3 moved=movePivot(p,0.f,float3(0,0,1),float3(0,0,2),options.z);
    float3x3 transfer=transformShape(float3x3(1,.5f,0,0,2,0,0,0,1),s);

    outputs[b]=id;
    outputs[b+1]=uint(profile);
    Identity block={schemaVersion,id,inputs[a+95],1};
    bool valid=validPrepared(prepared) && validPrepared(cpu) && matches(block,id,7) && !matches(block,id,8);
    outputs[b+2]=valid ? uint(f.status) : uint(Status.singular);
    outputs[b+3]=uint(disk.status);
    write4(b+4,float4(p,alpha));
    write4(b+8,float4(partial.center,partial.squared.z));
    write4(b+12,float4(cached.center,cached.squared.z));
    write4(b+16,float4(direct.squared,sigmoid(center.w)));
    write4(b+20,float4(s[0],s[1][1]));
    write4(b+24,float4(s[1][2],s[2][2],transfer[0].xy));
    write4(b+28,float4(cov,w));
    write4(b+32,float4(f.value.inverse,f.value.peak));
    write4(b+36,float4(extent,peak));
    write4(b+40,float4(disk.value,dw));
    write4(b+44,float4(ut.value.center,ut.value.covariance.xy));
    write4(b+48,float4(ut.value.covariance.z,color,depth.weighted,expectedDepth(depth).value));
    write4(b+52,layers);
    write4(b+56,float4(moved,visibility(options.z,scale.w)));
    write4(b+60,mul(spin,float4(1,1,1,1)));

    // JVP and pullback of a fixed-branch screen sample and of the skew disk.
    float3 seed=float3(.125f,.5f,-.25f);
    let fw=fwd_diff(screenValue)(diffPair(cov,seed));
    var rev=diffPair(cov,float3(0));
    bwd_diff(screenValue)(rev,1.f);
    write4(b+64,float4(rev.d,fw.d));
    let diskFw=fwd_diff(diskDepth)(diffPair(p,seed));
    var diskRev=diffPair(p,float3(0));
    bwd_diff(diskDepth)(diskRev,1.f);
    write4(b+68,float4(diskRev.d,diskFw.d));
    write4(b+72,float4(refineDiagonal(float3(1,2,3),row(a+92).xyz,true),depth.median));
    write4(b+76,float4(bezierWeights(options.z,scale.w),alpha*dw*color));
    float cachedAlpha=sigmoid(center.w)*exp(logVisibility(cached.squared,options.xy,profile));
    write4(b+80,float4(ewa(cached.center,cpu.residual,float2(8,6)),cachedAlpha*w*color));
    write4(b+84,float4(exp(-.5f*direct.squared.xy),logVisibility(direct.squared,options.xy,profile),cached.squared.y));
}
[Differentiable]
float screenValue(float3 c)
{
    float3 f=c+float3(.25f,0,.25f);
    return sqrt(det2(c)/det2(f))*weight(conic(f),float2(.5f,-.25f));
}
[Differentiable]
float diskDepth(float3 p)
{
    return diskHit(-p,float3(.125f,0,1),float3(1,0,.25f),float3(.5f,1,0)).z;
}
