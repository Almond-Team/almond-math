import almond.math.types;
import almond.math.numeric;
import almond.math.coefficients;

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

    uint a=4*i, b=14*i;
    float x=get(a+1),y=get(a+2),z=get(a+3);
    Op op=Op(inputs[a]);
    put(b,evaluate(op,x,y,z));
    outputs[b+1]=uint(tryEvaluate(op,x,y,z).status);
    put(b+2,reciprocalRoot(x));
    put(b+3,reciprocalRoot(x,true));
    put(b+4,remap(10.f,20.f,0.f,1.f,x,false));
    put(b+5,remap(10.f,20.f,0.f,1.f,x,true));
    put(b+6,selectBits(i%2==0,x,y));
    outputs[b+7]=uint(isNan(x)) | (uint(isInf(x))<<1) | (uint(isSubnormal(x))<<2) | (uint(finite(x))<<3);
    let sc=sineCosine(x);
    put(b+8,sc.x);
    put(b+9,sc.y);
    put(b+10,separated(x,y,z));
    put(b+11,mad(x,y,z));
    outputs[b+12]=uint(tryRemap(1.f,1.f,0.f,1.f,x,false).status);
    put(b+13,x+x);
}
