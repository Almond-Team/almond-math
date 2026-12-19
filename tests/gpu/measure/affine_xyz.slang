import almond.math.types;
import almond.math.linalg;
import almond.math.transforms;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
struct F {};

float4 rowAt(uint i)
{
    return asfloat(uint4(inputs[i], inputs[i+1], inputs[i+2], inputs[i+3]));
}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint n=params.count, i=tid.x;
    if (i>=n) return;
    uint base=3*n;
    let m=fromRows<F,F>(rowAt(base),rowAt(base+4),rowAt(base+8));
    Point3<F> p={asfloat(uint3(inputs[i],inputs[n+i],inputs[2*n+i]))};
    float3 q=transform(m,p).xyz;
    outputs[i]=asuint(q.x);
    outputs[n+i]=asuint(q.y);
    outputs[2*n+i]=asuint(q.z);
}
