import almond.math.harmonics;
import almond.math.harmonic_rotation;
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
    uint i=17*tid.x;
    RealSH c;
    for(uint j=0;j<16;++j)c.values[j]=asfloat(inputs[i+1+j]);
    let r=rotateSH(inputs,params.count*17,inputs[i],c);
    outputs[i]=uint(r.status);
    for(uint k=0;k<16;++k)outputs[i+1+k]=asuint(r.value.values[k]);
}
