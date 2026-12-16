import almond.math.types;
import almond.math.linalg;
import almond.math.ga.cga3;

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
    let r=cga3::similarity({float4(.70710678f,0,0,.70710678f)},float3(2,3,4),2.f).value;
    put(i,cga3::apply(r,{float3(x,.25f,-2.f)}).xyz.y);
}
