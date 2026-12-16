import almond.math.types;
import almond.math.packing;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint w=inputs[i];
    float2 v=almond::unpackHalf2x16(w);
    outputs[3*i]=almond::packHalf2x16(v);
    put(3*i+1,v.x);
    put(3*i+2,v.y);
}
