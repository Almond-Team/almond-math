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
[numthreads(BLOCK_SIZE,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint j=inputs[i],b=12*i;
    uint h=sampleWord(uint4(0,j,0,0));
    outputs[b]=h;
    put(b+1,unitInterval(h));
    uint2 sobol=sobolWords(j);
    outputs[b+2]=sobol.x;
    outputs[b+3]=sobol.y;
    float3 v=halton3(j);
    put(b+4,v.x);put(b+5,v.y);put(b+6,v.z);
    let point=hammersley(j,params.count);
    put(b+7,point.value.x);
    put(b+8,point.value.y);
    outputs[b+9]=uint(point.status);
    outputs[b+10]=sampleWord(i==0?uint4(0):i==1?uint4(1,2,3,4):uint4(0xffffffffu));
    put(b+11,unitInterval(j));
}
