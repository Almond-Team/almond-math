import almond.math.packing;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count) return;
    uint w=inputs[3*i];
    float2 pair=almond::unpackBfloat2x16(w);
    float2 values=asfloat(uint2(inputs[3*i+1],inputs[3*i+2]));
    outputs[6*i]=almond::packBfloatBits2x16(almond::unpackBfloatBits2x16(w));
    outputs[6*i+1]=asuint(pair.x);
    outputs[6*i+2]=asuint(pair.y);
    outputs[6*i+3]=almond::packBfloat2x16(pair);
    outputs[6*i+4]=almond::packBfloat2x16(values);
    outputs[6*i+5]=almond::packHalf2x16(values);
}
