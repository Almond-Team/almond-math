import almond.math.categorical;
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
    uint n=inputs[0];
    uint j=1+4*n+2*tid.x;
    let c=categoricalCdf(inputs,1,n,inputs[j]);
    let a=categoricalAlias(inputs,1,n,inputs[j+1],inputs[j]);
    uint k=4*tid.x;
    outputs[k]=c.value;
    outputs[k+1]=uint(c.status);
    outputs[k+2]=a.value;
    outputs[k+3]=uint(a.status);
}
