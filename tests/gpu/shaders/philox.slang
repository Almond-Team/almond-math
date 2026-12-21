import almond.math.philox;
import almond.math.sampling;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(BLOCK_SIZE,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if (tid.x>=params.count) return;
    uint i=tid.x*10, j=tid.x*10;
    uint4 counter=uint4(inputs[i],inputs[i+1],inputs[i+2],inputs[i+3]);
    uint2 key=uint2(inputs[i+4],inputs[i+5]);
    uint4 result=philox4x32_10(counter,key);
    for (uint k=0;k<4;++k) outputs[j+k]=result[k];
    counter.z=inputs[i+6];
    outputs[j+4]=philoxWord(key,counter);
    outputs[j+5]=asuint(openUnitInterval(inputs[i+7]));
    outputs[j+6]=asuint(unitInterval(inputs[i+7]));
    IntegerDraw draw=uniformBelow(key,counter,inputs[i+8],inputs[i+9]);
    outputs[j+7]=draw.value;
    outputs[j+8]=draw.attempts;
    outputs[j+9]=draw.error;
}
