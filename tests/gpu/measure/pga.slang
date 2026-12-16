import almond.math.types;
import almond.math.linalg;
import almond.math.ga.pga3;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
struct F {};
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;
    float x=get(i);
    let r=pga3::motor({float4(.70710678f,0,0,.70710678f)},float3(2,3,4)).value;
    pga3::Point p={float3(x,.25f,-2.f),1};
    put(i,pga3::apply(r,p).numerator.y);
}
