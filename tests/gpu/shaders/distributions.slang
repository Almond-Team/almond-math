import almond.math.distributions;
import almond.math.philox;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if (tid.x>=params.count) return;
    uint i=inputs[tid.x], j=tid.x*6;
    uint4 words=philox4x32_10(uint4(i%4096,0,0,0),uint2(123456789,i/4096));
    float2 u=float2(openUnitInterval(words.x),openUnitInterval(words.y));
    if (i==65536) u.x=0;
    if (i==65537) u.x=1;
    float scale=i==65538?0.f:1.f;
    let a=normalSample(u,0.f,scale);
    let b=logNormalSample(u,0.f,0.5f*scale);
    let c=exponentialSample(u.x,2.f*scale);
    outputs[j]=asuint(a.value); outputs[j+1]=asuint(b.value); outputs[j+2]=asuint(c.value);
    outputs[j+3]=uint(a.status); outputs[j+4]=uint(b.status); outputs[j+5]=uint(c.status);
}
