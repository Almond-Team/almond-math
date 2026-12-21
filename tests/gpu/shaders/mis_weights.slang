import almond.math.mis;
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
    uint i=5*tid.x;
    MisEvent<2> event;
    float allocation[2];
    for(uint k=0;k<2;k++)
    {
        event.density[k]=asfloat(inputs[i+k]);
        allocation[k]=asfloat(inputs[i+k+2]);
    }
    for(uint j=0;j<4;j++)
    {
        let w=event.weight(j%2,allocation,inputs[i+4]!=0,j>=2);
        outputs[8*tid.x+2*j]=asuint(w.value);
        outputs[8*tid.x+2*j+1]=uint(w.status);
    }
}
