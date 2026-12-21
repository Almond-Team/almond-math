import almond.math.sobol;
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
    uint j=tid.x*3, k=tid.x*4;
    uint index=inputs[j], d=inputs[j+1];
    let word=sobolWord(index,d);
    let shifted=scrambledSobol(index,d,uint2(17,inputs[j+2]));
    outputs[k]=word.value;
    outputs[k+1]=uint(word.status);
    outputs[k+2]=shifted.value;
    outputs[k+3]=uint(shifted.status);
}
