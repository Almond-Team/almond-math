import almond.math.types;
import almond.math.packing;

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

    uint a=i*4,b=i*16;
    float4 x=float4(get(a),get(a+1),get(a+2),get(a+3));
    let un=packNormalized(x,false);
    let sn=packNormalized(x,true);
    outputs[b]=un.value;
    outputs[b+1]=sn.value;
    outputs[b+2]=packNormalized(x.xy,false).value;
    outputs[b+3]=packNormalized(x.xy,true).value;
    outputs[b+4]=uint(sn.status);
    outputs[b+5]=uint(un.status);
    outputs[b+6]=almond::packHalf2x16(x.xy);
    let n=packOct(x.xyz);
    outputs[b+7]=uint(n.status);
    outputs[b+8]=n.value;
    store3(b+9,unpackOct(n.value));
    put(b+12,unpackNormalized<4>(0x80818081u,true).x);
    put(b+13,unpackNormalized<4>(0x80818081u,true).y);
    put(b+14,unpackNormalized<2>(0x80018000u,true).x);
    put(b+15,unpackNormalized<2>(0x80018000u,true).y);

}
