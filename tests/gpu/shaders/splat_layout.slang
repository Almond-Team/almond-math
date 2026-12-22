import almond.math.gs.records;
using namespace almond::math::gs;
struct LayoutProbe
{
    Disc disc;
    Motion motion;
    Appearance sh;
    Gradient gradient;
    Factor4 spin;
    Conditional conditional;
    Projected projected;
    Identity key;
    Covariance3 a,b;
    Covariance2 c,d;
    uint2 stamp;
}
[[vk::binding(0,0)]] StructuredBuffer<LayoutProbe> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<LayoutProbe> outputs;
struct Params { uint count; }
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count) return;
    LayoutProbe p=inputs[tid.x];
    // Access by logical index as well as copying the marked storage.
    p.stamp=uint2(asuint(p.conditional.crossRows[1][3]),asuint(p.spin.factor[2][0]));
    p.key.active=matches(p.key,p.key.id,9)?1:0;
    outputs[tid.x]=p;
}
