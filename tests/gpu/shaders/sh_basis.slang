import almond.math.harmonics;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=4*tid.x,j=17*tid.x;
    let sh=shBasis(asfloat(uint3(inputs[i],inputs[i+1],inputs[i+2])),inputs[i+3]);
    outputs[j]=uint(sh.status);
    for(uint k=0;k<16;k++)outputs[j+1+k]=asuint(sh.value.values[k]);
}
