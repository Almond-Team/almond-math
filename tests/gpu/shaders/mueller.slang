import almond.math.polarization;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=tid.x*3,j=tid.x*10;
    float c=asfloat(inputs[i]),s=asfloat(inputs[i+1]);
    WaveFrame f={float3(1,0,0),float3(0,1,0),float3(0,0,1)};
    WaveFrame g={float3(c,s,0),float3(-s,c,0),f.d};
    WaveFrame h={f.b,-f.a,f.d};
    float r=0.70710678118f;
    WaveFrame diag={float3(r,r,0),float3(-r,r,0),f.d};
    Stokes x={f,float4(1,0,0,0)};
    let p=linearPolarizer(f);
    let wave=retarder(f,asfloat(inputs[i+2]));
    let crossed=composeMueller(reframeMueller(linearPolarizer(h),g,f).value,reframeMueller(p,f,g).value);
    let a=composeMueller(reframeMueller(wave.value,g,f).value,reframeMueller(linearPolarizer(diag),f,g).value);
    let y=applyMueller(a.value,x);
    outputs[j]=uint(y.status);
    outputs[j+1]=asuint(applyMueller(p,x).value.iquv.x);
    outputs[j+2]=asuint(applyMueller(crossed.value,x).value.iquv.x);
    for(uint k=0;k<4;k++)outputs[j+3+k]=asuint(y.value.iquv[k]);
    outputs[j+7]=uint(composeMueller(linearPolarizer(h),p).status);
    outputs[j+8]=uint(a.status);
    outputs[j+9]=uint(crossed.status);
}
