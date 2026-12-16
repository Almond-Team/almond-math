import almond.math.types;
import almond.math.packing;
import almond.math.color;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
void store3(uint b,float3 v){put(b,v.x);put(b+1,v.y);put(b+2,v.z);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint a=4*i,b=24*i;
    HdrRgb x={float3(get(a),get(a+1),get(a+2))};
    float ev=get(a+3);
    let lab=toOklab(x);
    let mapped=toneMap(x,ev,Tone.reinhard);
    let aces=toneMap(x,ev,Tone.acesFitted);
    store3(b,lab.value.lab);
    store3(b+3,fromOklab(lab.value).value.rgb);
    store3(b+6,mapped.value.rgb);
    store3(b+9,aces.value.rgb);
    store3(b+12,toSrgb({x.rgb}).value.rgb);
    store3(b+15,toLinear({x.rgb}).value.rgb);
    outputs[b+18]=uint(lab.status);
    outputs[b+19]=uint(mapped.status);
    outputs[b+20]=uint(aces.status);
    outputs[b+21]=uint(boundedColor(x,Gamut.reject).status);
    outputs[b+22]=packNormalized(float4(toSrgb(mapped.value).value.rgb,1),false).value;
    put(b+23,boundedColor(x,Gamut.clamp).value.rgb.x);

}
