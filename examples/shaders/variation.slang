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
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint choice=sampleWord(uint4(17,inputs[i],1,2))&1;
    float2 p=float2(.5f,-.25f)*float2(2,3)+float2(.25f,.125f);
    float2 q=choice==0?sin(p):p/dot(p,p);
    outputs[3*i]=choice;
    put(3*i+1,q.x);put(3*i+2,q.y);
}
