import almond.math.harmonics;
import almond.math.harmonic_rotation;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i){return asfloat(inputs[i]);}
#if SH_OP == 2
groupshared float tile[16][64];
#endif

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID, uint lane:SV_GroupIndex, uint3 group:SV_GroupID)
{
    uint i=tid.x;
#if SH_OP == 1
    if(i>=params.count)return;
    RealSH c;
    for(uint k=0;k<16;k++)c.values[k]=get(84+16*i+k);
    let r=rotateSH(inputs,0,3,c);
    for(uint m=0;m<16;m++)outputs[i*16+m]=asuint(r.value.values[m]);
#elif SH_OP == 0
    if(i>=params.count)return;
    uint j=16+3*i;
    let b=shBasis(float3(get(j),get(j+1),get(j+2)),3);
    float sum=0.f;
    for(uint k=0;k<16;k++)sum+=b.value.values[k]*get(k);
    outputs[i]=asuint(sum);
#else
    uint j=4*i;
    float3 d=i<params.count?float3(get(j),get(j+1),get(j+2)):float3(0,0,1);
    let b=shBasis(d,3);
    float weighted=i<params.count?get(j+3):0.f;
    for(uint k=0;k<16;k++)tile[k][lane]=weighted*b.value.values[k];
    GroupMemoryBarrierWithGroupSync();
    for(uint width=32;width>0;width/=2)
    {
        if(lane<width)
            for(uint k=0;k<16;k++)tile[k][lane]+=tile[k][lane+width];
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane<16)outputs[16*group.x+lane]=asuint(tile[lane][0]);
#endif
}
