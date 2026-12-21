import almond.math.psh;
import almond.math.polarization;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

float3 triple(uint i) {return asfloat(uint3(inputs[i],inputs[i+1],inputs[i+2]));}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=tid.x*71,j=tid.x*121;
    WaveFrame f={triple(i),triple(i+3),triple(i+6)};
    Stokes x={f,float4(triple(i+9),asfloat(inputs[i+12]))};
    float weight=asfloat(inputs[i+13]);
    uint degree=inputs[i+14];
    PSH c;
    for(uint k=0;k<56;k++)c.values[k]=asfloat(inputs[i+15+k]);
    let b=pshBasis(f,degree);
    let r=rotatePSH(inputs,params.count*71,degree,c);
    let a=accumulatePSH(r.value,b.value,x,weight);
    let y=evaluatePSH(a.value,b.value);
    outputs[j]=uint(b.status);
    outputs[j+1]=uint(r.status);
    outputs[j+2]=uint(a.status);
    outputs[j+3]=uint(y.status);
    outputs[j+4]=uint(rotatePSH(inputs,params.count*71+84,degree,c).status);
    for(uint k=0;k<56;k++)
    {
        outputs[j+5+k]=asuint(r.value.values[k]);
        outputs[j+61+k]=asuint(a.value.values[k]);
    }
    for(uint k=0;k<4;k++)outputs[j+117+k]=asuint(y.value.iquv[k]);
}
