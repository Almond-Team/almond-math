import almond.math.harmonics;
import almond.math.harmonic_filter;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=tid.x*5,j=tid.x*33;
    let basis=shBasis(asfloat(uint3(inputs[i],inputs[i+1],inputs[i+2])),3);
    RealSH c;
    for(uint k=0;k<16;k++)c.values[k]=1.f;
    let sum=accumulateSH(c,basis.value,asfloat(inputs[i+3]),asfloat(inputs[i+4]));
    outputs[j]=uint(sum.status);
    let e=lambertSH(sum.value,LambertResponse.irradiance);
    let l=lambertSH(sum.value,LambertResponse.unitAlbedo);
    for(uint a=0;a<16;a++)
    {
        outputs[j+1+a]=asuint(e.values[a]);
        outputs[j+17+a]=asuint(l.values[a]);
    }
}
