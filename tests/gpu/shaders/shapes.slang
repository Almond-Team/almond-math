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
struct Space {};
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    Coefficients<Space,2,3,4,36> a;
    a.strides=i==0 ? uint3(16,5,1) : uint3(1,3,9);
    for(uint k=0;k<36;++k) a.values[k]=999.f;
    for(uint k=0;k<24;++k) a.values[a.offset(k)]=get(k);
    let checked=map(Op.divide,a,a,a);
    let red=reduce(a,Predicate.equal,0.f);
    let empty=emptyReduction();
    uint b=i*24;
    outputs[b]=uint(checked.status);
    outputs[b+1]=checked.index;
    outputs[b+2]=red.firstOf;
    outputs[b+3]=red.lastOf;
    outputs[b+4]=red.countTrue;
    outputs[b+5]=red.argmin;
    outputs[b+6]=red.argmax;
    put(b+7,red.sum);
    put(b+8,red.product);
    put(b+9,red.low);
    put(b+10,red.high);
    outputs[b+11]=uint(red.anyOf() && !red.noneOf() && !red.allOf());
    outputs[b+12]=uint(empty.allOf() && empty.noneOf() && !empty.anyOf() && empty.sum==0 && empty.product==1);
    outputs[b+13]=empty.firstOf;
    outputs[b+14]=empty.argmax;
    Coefficients<Space,1,1,1,1> scalar;
    scalar.strides=uint3(1);
    scalar.values[0]=get(0);
    put(b+15,map(Op.squared,scalar,scalar,scalar).value.values[0]);
    float3 v=float3(get(0),get(1),get(2));
    float2x3 m=float2x3(v,v);
    put(b+16,map(Op.squared,v,v,v).value.x);
    put(b+17,map(Op.squared,m,m,m).value[1][0]);
    put(b+18,map(Op.squared,a,a,a).value.values[a.offset(0)]);
    put(b+19,square(get(0)));
    for(uint k=20;k<24;++k) outputs[b+k]=0;

}
