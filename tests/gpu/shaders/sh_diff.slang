import almond.math.harmonics;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i){return asfloat(inputs[i]);}
float4 get4(uint i){return float4(get(i),get(i+1),get(i+2),get(i+3));}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=39*tid.x,o=21*tid.x;
    float3 d=get4(i).xyz,v=get4(i+3).xyz;
    float seed=get(i+6);
    float4 c0=get4(i+7),c1=get4(i+11),c2=get4(i+15),c3=get4(i+19);
    let result=fwd_diff(shValue)(diffPair(d,v),diffPair(c0,get4(i+23)),diffPair(c1,get4(i+27)),
                                 diffPair(c2,get4(i+31)),diffPair(c3,get4(i+35)));
    outputs[o]=asuint(result.p);
    outputs[o+1]=asuint(result.d);
    var x=diffPair(d,float3(0));
    var a=diffPair(c0,float4(0));
    var b=diffPair(c1,float4(0));
    var c=diffPair(c2,float4(0));
    var e=diffPair(c3,float4(0));
    bwd_diff(shValue)(x,a,b,c,e,seed);
    for(uint k=0;k<3;k++)outputs[o+2+k]=asuint(x.d[k]);
    for(uint j=0;j<4;j++)
    {
        outputs[o+5+j]=asuint(a.d[j]);
        outputs[o+9+j]=asuint(b.d[j]);
        outputs[o+13+j]=asuint(c.d[j]);
        outputs[o+17+j]=asuint(e.d[j]);
    }
}
