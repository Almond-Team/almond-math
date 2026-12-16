import almond.math.numeric;

#ifndef GROUP_SIZE
#define GROUP_SIZE 64
#endif

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(GROUP_SIZE,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= params.count) return;
    uint value = inputs[tid.x];
    // Exercise the imported function without rounding the integer payload.
    outputs[tid.x] = value ^ asuint(almond::square(0.f));
}
