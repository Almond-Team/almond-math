import almond.math.gs.records;
import almond.math.gs.appearance;

using namespace almond::math::gs;
[[vk::binding(0,0)]] StructuredBuffer<Sample> samples;
[[vk::binding(1,0)]] RWStructuredBuffer<ViewSample> views;
struct Params { uint count; uint generation; float time; uint eye; float4 camera; }
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(32,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count) return;
    Sample s=samples[i];
    float3 v=s.centerAlpha.xyz-params.camera.xyz;
    bool accept=s.key.active!=0 && v.z>0.f && s.centerAlpha.w>0 && s.centerAlpha.w<=1.f;
    float a=accept?s.centerAlpha.w:0.f;
    float2 xy=accept?params.camera.w*v.xy/v.z:float2(0);
    ViewSample r={s.key,float4(xy,v.z,a),layer(0.28209479177387814f*s.dc.xyz,a)};
    r.key.active=accept?1u:0u;
    views[params.eye*params.count+i]=r;
}
