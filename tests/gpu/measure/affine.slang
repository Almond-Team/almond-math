import almond.math.types;
import almond.math.linalg;
import almond.math.transforms;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
struct F {};
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;
    float x=get(i);
    let m=fromRows<F,F>(float4(2,1,0,1),float4(0,3,1,2),float4(0,0,4,3));
    Point3<F> p={float3(x,.25f,-2.f)};
    put(i,transform(m,p).xyz.x);
}
