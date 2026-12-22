import almond.math.fractal_complex;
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
    uint offset=32*tid.x;
    FractalInput p=fractalInput(inputs,offset);
    FractalState s=fractalInit(p);
    fractalStep(p,s);
    fractalStore(outputs,offset,s);
}
