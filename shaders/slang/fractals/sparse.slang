import almond.math.fractal_projection;
import almond.math.fractal_sparse;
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
    uint src=132*tid.x, dst=10*tid.x, n=inputs[src+1];
    bool square=inputs[src+5]==0;
    bool valid=inputs[src]==1 && (n==2 || n==4 || n==8 || (!square && n==3))
        && inputs[src+2]==n && inputs[src+3]==12 && inputs[src+4]==1 && inputs[src+5]<=1;
    outputs[dst]=inputs[src+128];
    uint status=valid?0:1;
    for(uint r=0;r<8;++r)
    {
        uint result=0x7fc0abcd;
        if(valid && r<n)
        {
            float x;
            if(square) x=fractalCliffordSquare(inputs,src+112,src+120,n,r,asfloat(inputs[src+8+r]));
            else x=fractalAxis(inputs,src,src+120,r);
            if(!isfinite(x)) status=2;
            result=asuint(x);
        }
        outputs[dst+2+r]=result;
    }
    outputs[dst+1]=status;
}
