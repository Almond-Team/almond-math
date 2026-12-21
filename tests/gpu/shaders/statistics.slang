import almond.math.statistics;
import almond.math.types;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x;
    if (id>=params.count) return;
    uint start=3+8*id, outBase=10*id;
    uint left[4]={0,0,0,0}, right[4]={0,0,0,0};
    Moments1 a={0,0,0}, b={0,0,0};
    uint status=0;
    for (uint j=0;j<8;++j)
    {
        float x=asfloat(inputs[start+j]);
        let slot=histogramSlot(inputs,0,3,x,(id&1)!=0);
        if (slot.status!=Status.ok) {status=uint(slot.status); break;}
        Moments1 item={1,x,0};
        let partial=mergeMoments(j<4?a:b,item);
        if (partial.status!=Status.ok) {status=uint(partial.status); break;}
        if (j<4) {a=partial.value; left[slot.value]++;}
        else {b=partial.value; right[slot.value]++;}
    }
    let merged=mergeMoments(a,b);
    for (uint i=0;i<4;++i) outputs[outBase+i]=mergeCounts(left[i],right[i]).value;
    outputs[outBase+4]=merged.value.count;
    outputs[outBase+5]=asuint(merged.value.mean);
    outputs[outBase+6]=asuint(merged.value.central);
    outputs[outBase+7]=uint(merged.status);
    outputs[outBase+8]=uint(mergeCounts(0xffffffffu,1).status);
    outputs[outBase+9]=status;
}
