import almond.math.types;
import almond.math.sampling;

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

    uint j=(i*173u)&255u,b=i*8;
    put(b,blueNoise(inputs,uint3(16,16,1),uint3(j%16,j/16,0),256).value);
    put(b+1,blueNoise(inputs,uint3(3,5,2),uint3(4,7,3),30).value);
    outputs[b+2]=uint(blueNoise(inputs,uint3(3,5,2),uint3(0),29).status);
    outputs[b+3]=uint(blueNoise(inputs,uint3(0,5,2),uint3(0),30).status);
    outputs[b+4]=uint(radicalInverse(i,1).status);
    outputs[b+5]=uint(hammersley(i,0).status);
    put(b+6,hammersley(1,4).value.x);
    put(b+7,hammersley(1,4).value.y);
}
