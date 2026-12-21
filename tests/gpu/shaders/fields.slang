import almond.math.fields;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=params.count)return;
    let r=predictField(inputs,21*id.x,21);
    outputs[5*id.x]=r.status;
    for(uint i=0;i<4;i++)outputs[5*id.x+1+i]=asuint(r.values[i]);
}
