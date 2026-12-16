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
    results[id.x] = asuint(almond::square(x));
}
