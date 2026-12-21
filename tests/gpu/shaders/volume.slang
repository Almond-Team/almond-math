import almond.math.types;
import almond.math.color;
import almond.math.packing;
import almond.math.interpolation;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i){return asfloat(inputs[i]);}
void put(uint i,float value){outputs[i]=asuint(value);}
struct Space {};
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count)return;
    uint base=1+8*i, outBase=5*i;
    float3 p=float3(get(base),get(base+1),get(base+2));
    float2 v[4];
    for(int h=0;h<4;++h){
        uint w=inputs[base+3+h];
        v[h]=inputs[0]==0?unpackHalf2x16(w):unpackBfloat2x16(w);
    }
    float y=trilinearCell(float4(v[0],v[1]),float4(v[2],v[3]),p);
    let color=toSrgb({float3(y,y*0.5f,1-y)});
    put(outBase,y);
    for(int h=0;h<3;++h)put(outBase+1+h,color.value.rgb[h]);
    outputs[outBase+4]=uint(color.status);
}
