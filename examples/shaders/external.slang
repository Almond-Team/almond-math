import almond.math.algebra_types;
import almond.math.algebra_tensor;
import almond.math.algebra_groups;
import almond.math.pose;
import almond.math.skinning;
import almond.math.types;
import almond.math.numeric;
import almond.math.coefficients;
import almond.math.linalg;
import almond.math.transforms;
import almond.math.camera;
import almond.math.color;
import almond.math.packing;
import almond.math.geometry;
import almond.math.sampling;
import almond.math.ga.ega3;
import almond.math.ga.pga3;
import almond.math.ga.cga3;

using namespace almond;
struct LocalFrame {};
struct TargetFrame {};

// The application chooses bindings and workgroup size. Each module operates on values.
float checkedSquare(float x)
{
    Tensor234 tensor;
    tensor.stridesCapacity=uint4(16,5,1,36);
    for (uint j=0;j<36;++j) tensor.values[j]=0;
    tensor.values[29]=x;
    let value=contractMiddle(tensor,uint2(1,3),float3(1,-2,1));
    float4 identity=float4(1,0,0,0);
    RigidPair palette[4];
    for(uint k=0;k<4;++k)
    {
        palette[k].real=identity;
        palette[k].dual=float4(0,0.5f*x,0,0);
    }
    let blend=dqs4(palette,uint4(0,1,2,3),float4(1,1,1,1));
    if (blend.status!=Status.ok || value.status!=Status.ok) return -1;
    Point3<LocalFrame> p={float3(0,0,1)};
    let q=skinPoint<LocalFrame,TargetFrame>(blend.value.pair,p);
    Rigid<LocalFrame,TargetFrame> g={{identity},float3(0)};
    Twist<LocalFrame> step={float3(0),float3(value.value,0,0)};
    let mapped=transform(rightUpdate(g,step),p);
    Spin4Pair spin={identity,identity};
    float4 result=spin4Action(spin,float4(mapped.xyz,1));
    return result.x*q.xyz.x;
}

[[vk::binding(FIRST,0)]] StructuredBuffer<uint> values;
[[vk::binding(SECOND,0)]] RWStructuredBuffer<uint> results;
struct Parameters { uint count; };
[[vk::push_constant]] Parameters parameters;

[shader("compute")]
[numthreads(GROUP,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= parameters.count) return;
    float x = asfloat(values[id.x]);
    results[id.x] = asuint(checkedSquare(x));
}
