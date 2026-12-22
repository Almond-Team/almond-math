import almond.math.fractal_spatial;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float4 read4(uint i){return asfloat(uint4(inputs[i],inputs[i+1],inputs[i+2],inputs[i+3]));}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=tid.x*32,o=tid.x*16;
    float4 a=read4(i+4),b=read4(i+8),c=read4(i+12),d=read4(i+16);
    SpatialParams p={inputs[i+1],inputs[i+2],c.x,c.y,c.z,c.w,d.x,d.y,read4(i+20)};
    SpatialProbe s=spatialProbe(p,a.xyz);
    SpatialRay r=spatialMarch(p,a.xyz,b.xyz,float2(a.w,b.w),d.z,inputs[i+3],inputs[i+24]);
    outputs[o]=inputs[i];outputs[o+1]=s.status;outputs[o+2]=s.index;outputs[o+3]=r.samples;
    for(uint k=0;k<4;++k)outputs[o+4+k]=asuint(s.state[k]);
    outputs[o+8]=asuint(s.stretch);outputs[o+9]=asuint(s.estimate);
    outputs[o+10]=asuint(r.t);outputs[o+11]=asuint(r.value);
    outputs[o+12]=r.refined;outputs[o+13]=r.stop;outputs[o+14]=r.result;outputs[o+15]=1;
}
