import almond.math.probability;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;
    uint j=i*4;
    AreaDensity area = {asfloat(inputs[j]),WeightStatus(inputs[j+3])};
    SolidAngleDensity density=areaToSolidAngle(area,asfloat(inputs[j+1]),asfloat(inputs[j+2]));
    outputs[2*i]=asuint(density.value);
    outputs[2*i+1]=uint(density.status);
}
