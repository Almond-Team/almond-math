import almond.math.fft_local;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<float2> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float2> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint n=params.count;
    if(group.x!=0||n==0||n>1024)return;
    for(uint k=lane;k<n;k+=64)fftPut(k,inputs[k]);
    uint bank=fftStockham(inputs,n,n,n,lane);
    for(uint k=lane;k<n;k+=64)outputs[k]=fftGet(bank,k);
}
