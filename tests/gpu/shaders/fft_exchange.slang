[[vk::binding(0,0)]] StructuredBuffer<float2> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint n=params.count/2;
    if(tid.x>=params.count)return;
    uint row=tid.x/n;
    uint k=tid.x%n;
    uint bins=n/2+1;
    float2 pair=inputs[row*(bins+1)+k/2];
    outputs[row*(2*bins+2)+k]=k%2==0?pair.x:pair.y;
}
