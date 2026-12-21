import almond.math.fft_dispatch;
import almond.math.fft_local;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<float2> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float2> outputs;
[[vk::binding(2,0)]] StructuredBuffer<float2> phases;
[[vk::push_constant]] FFTParams params;

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    let p=params;
    uint id=fftGroup(p,group);
    if(id>=p.groups)return;
    id+=p.base;
    uint width=p.length/p.radix;
    uint line=id/width,col=id%width;
    uint f=col%p.previous;
    uint step=p.length/(p.previous*p.radix);
    for(uint j=lane;j<p.radix;j+=64)
    {
        float2 a=inputs[fftAt(line,col+j*width,p.length,p.stride)];
        if(p.previous>1 && (p.flags&16)!=0)a=fftMultiply(a,phases[p.root+j*f*step]);
        fftPut(j,a);
    }
    uint bank=fftStockham(phases,p.root,p.length,p.radix,lane);
    for(uint j=lane;j<p.radix;j+=64)
    {
        uint k=(col/p.previous*p.radix+j)*p.previous+f;
        outputs[fftAt(line,k,p.length,p.stride)]=fftGet(bank,j);
    }
}
