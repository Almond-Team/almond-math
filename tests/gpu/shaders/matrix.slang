[[vk::binding(0,0)]] StructuredBuffer<float2x3> matrices;
[[vk::binding(1,0)]] RWStructuredBuffer<float2> results;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(32,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x >= params.count) return;
    float2x3 m = matrices[tid.x];
    uint i=tid.x*4;
    results[i+0]=mul(m,float3(1,0,0));
    results[i+1]=mul(m,float3(0,1,0));
    results[i+2]=mul(m,float3(0,0,1));
    results[i+3]=mul(m,float3(7,8,9));
}
