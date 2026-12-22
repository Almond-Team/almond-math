import almond.math.fractal_projection;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count) return;
    uint src=112+9*tid.x, dst=10*tid.x, rows=inputs[1];
    outputs[dst]=inputs[src];
    bool valid=inputs[0]==1 && rows>0 && rows<=8 && inputs[2]>0 && inputs[2]<=8 &&
        ((inputs[3]==12 && inputs[4]==1) || (inputs[3]==1 && inputs[4]==12)) &&
        inputs[5]<=1 && inputs[6]==9 && inputs[7]==10;
    uint status=valid?0:1;
    for(uint r=0;r<8;++r)
    {
        uint result=0x7fc0abcd;
        if(valid && r<rows)
        {
            float x=fractalAxis(inputs,0,src+1,r);
            if(!isfinite(x)) status=2;
            result=asuint(x);
        }
        outputs[dst+2+r]=result;
    }
    outputs[dst+1]=status;
}
