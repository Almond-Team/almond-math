import almond.math.markov;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(BLOCK_SIZE,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x;
    if(i>=params.count)return;
    BinaryChain chain={inputs[3*i],inputs[3*i+1],inputs[3*i+2]};
    uint count=0,attempts=0,decision=0,status=0;
    for(uint j=0;j<2048;j++)
    {
        let d=binaryTransition(chain,uint2(123456789,3),1,2,64);
        status|=d.error;
        attempts+=d.attempts;
        decision=decision*31+chain.state;
        if(j>=128) count+=chain.state;
    }
    outputs[6*i]=chain.step;outputs[6*i+1]=chain.state;
    outputs[6*i+2]=count;outputs[6*i+3]=attempts;
    outputs[6*i+4]=decision;outputs[6*i+5]=status;
}
