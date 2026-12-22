import almond.math.fractal_zoom;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float2 pairAt(uint i){return asfloat(uint2(inputs[i],inputs[i+1]));}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count||inputs[0]!=1||i>=inputs[1])return;
    uint src=4+8*i, dst=8*i, base=inputs[3]+2*inputs[src+1];
    uint n=inputs[src+2], limit=inputs[src+3];
    float2 dz=pairAt(src+4), dc=pairAt(src+6), z=0;
    const float unit=0.0000019073486328125;
    float error=unit*length(dz), trap=asfloat(0x7f7fffff);
    uint decision=2, step=0;
    for(uint j=0;j<n;++j)
    {
        uint k=base+2*j;
        if(k+1>=inputs[2])break;
        float2 a=pairAt(k);
        step=j;
        z=a+dz;
        float d=length(z), uncertainty=error+unit*(length(a)+length(dz));
        if(!zoomRepresentable(a)||!zoomRepresentable(dz)||!zoomRepresentable(dc)||
           !isfinite(d+uncertainty)||abs(d-2)<=uncertainty||(uncertainty>0&&d<=uncertainty))break;
        trap=min(trap,d);
        if(d>2||j==limit){decision=d>2?1:0;break;}
        if(j+1<n){
            error=(2*d+error)*error+unit*((2*length(a)+length(dz))*length(dz)+length(dc));
            dz=zoomCorrection(a,dz,dc);
        }
    }
    outputs[dst]=inputs[src]; outputs[dst+1]=decision;outputs[dst+2]=step;
    outputs[dst+3]=asuint(trap);outputs[dst+4]=asuint(z.x);outputs[dst+5]=asuint(z.y);
    outputs[dst+6]=asuint(dz.x);outputs[dst+7]=asuint(dz.y);
}
