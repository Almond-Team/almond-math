import almond.math.fft_dispatch;
import almond.math.fft_local;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
[[vk::binding(2,0)]] StructuredBuffer<float2> table;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
[[vk::push_constant]] FFTParams params;

float2 loadPair(uint i) {return asfloat(uint2(inputs[2*i],inputs[2*i+1]));}
void storePair(uint i,float2 v) {outputs[2*i]=asuint(v.x);outputs[2*i+1]=asuint(v.y);}
float2 conjugated(float2 v){return float2(v.x,-v.y);}
void report(uint code){uint old;InterlockedOr(status[0],code,old);}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    let p=params;
    uint id=fftGroup(p,group);
    if(id>=p.groups)return;
    uint i=(id+p.base)*64+lane;
    if(p.op==0){if(i==0)status[0]=0;return;}
    if(i>=p.count)return;
    uint kind=p.flags&3;
    if(p.op==1)
    {
        uint4 v=fftCoord(p,i);
        uint4 other=fftOpposite(p,v);
        bool mirrored=kind==2 && v.x>p.x/2;
        uint a=fftAddress(p,mirrored?other:v);
        float2 value;
        if(kind==1)value=float2(asfloat(inputs[a]),0);
        else value=loadPair(a);
        if(mirrored)value=conjugated(value);
        if(!all(isfinite(value)))report(1);
        if(kind==2 && (p.flags&8)==0 && (v.x==0||v.x*2==p.x))
        {
            float2 diff=value-conjugated(loadPair(fftAddress(p,other)));
            float error=all(other==v)?abs(value.y):length(diff);
            if(!(error<=asfloat(p.tolerance)))report(2);
        }
        storePair(i,value);
    }
    else if(p.op==3)
    {
        uint col=(i/p.stride)%p.length;
        uint j=col/(p.length/p.radix);
        uint f=col%p.previous;
        storePair(i,fftMultiply(loadPair(i),table[p.root+j*f*(p.length/(p.radix*p.previous))]));
    }
    else if(p.op==4)
    {
        uint j=i%p.padded;
        float2 v=0.f;
        if(j<p.length)v=fftMultiply(loadPair(fftAt(i/p.padded,j,p.length,p.stride)),table[p.aux+j]);
        storePair(i,v);
    }
    else if(p.op==5)storePair(i,fftMultiply(loadPair(i),table[p.root+i%p.padded]));
    else if(p.op==6)
    {
        uint j=i%p.length;
        float2 v=fftMultiply(loadPair(i/p.length*p.padded+j),table[p.aux+j]);
        storePair(fftAt(i/p.length,j,p.length,p.stride),v);
    }
    else if(p.op==7)
    {
        uint tile=p.length*p.stride;
        uint j=i%tile;
        storePair(i-j+j%p.stride*p.length+j/p.stride,loadPair(i));
    }
    else if(p.op==8 && status[0]==0)
    {
        uint4 v=fftCoord(p,i);
        if(kind==1 && v.x>p.x/2)return;
        uint dst=fftAddress(p,v);
        float2 value=loadPair(i)*asfloat(p.scale);
        if(kind==1 && (v.x==0||v.x*2==p.x))
        {
            uint4 partner=fftOpposite(p,v);
            uint j=((partner.w*p.z+partner.z)*p.y+partner.y)*p.x+partner.x;
            if(i==j)value.y=0.f;
            else if(i>j)value=conjugated(loadPair(j))*asfloat(p.scale);
        }
        if(kind==2)outputs[dst]=asuint(value.x);
        else storePair(dst,value);
    }
}
