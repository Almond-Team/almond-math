import almond.math.gs.records;
import almond.math.gs.motion;

using namespace almond::math::gs;
[[vk::binding(0,0)]] StructuredBuffer<Particle> input;
[[vk::binding(1,0)]] RWStructuredBuffer<Sample> samples;
struct Params { uint count; uint generation; float time; uint eye; float4 camera; }
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count) return;
    Particle p=input[i];
    float3 x=atTime(p.centerAlpha.xyz,p.velocityTime.xyz,0.f,0.f,params.time-p.velocityTime.w);
    Sample s={p.key,float4(x,p.centerAlpha.w),p.dc};
    s.key.active=matches(p.key,p.key.id,params.generation) && all(isfinite(x)) ? 1u : 0u;
    samples[i]=s;
}
