import almond.math.fft_dispatch;
import almond.math.fft_local;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<float2> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<float2> outputs;
[[vk::binding(2,0)]] StructuredBuffer<float2> phases;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
[[vk::push_constant]] FFTParams params;

// Optional pipeline key from Pass::block_constants(). The default path uses only push constants.
[[vk::constant_id(0)]] const uint period = 1;
[[vk::constant_id(1)]] const uint size = 1;
[[vk::constant_id(2)]] const uint previous = 1;
[[vk::constant_id(3)]] const uint stride = 1;
[[vk::constant_id(4)]] const uint flags = 0;
[[vk::constant_id(5)]] const uint stages = 0;
[[vk::constant_id(6)]] const uint rows = 1;

// The first and last blocks can absorb conversion between the logical
// and zero-padded domains. No padded element has an external address.
float2 loadValue(FFTParams p, uint addr, uint n, uint mode)
{
    uint j=addr%n;
    if ((mode&1024)!=0)
    {
        if (j>=p.sx) return 0.f;
        addr=fftAt(addr/n,j,p.sx,p.sy);
    }
    float2 v=inputs[addr];
    if ((mode&1024)!=0) v=fftMultiply(v,phases[p.sz+j]);
    return v;
}

void storeValue(FFTParams p, uint addr, float2 v, uint n, uint mode)
{
    if ((mode&2048)!=0)
    {
        uint j=addr%n;
        if (j>=p.sx) return;
        addr=fftAt(addr/n,j,p.sx,p.sy);
        v=fftMultiply(v,phases[p.sz+j]);
    }
    if ((mode&512)!=0) v*=asfloat(p.scale);
    outputs[addr]=v;
}

// Classify a whole register tuple with a single unsigned comparison and
// one cold atomic. The largest magnitude bit pattern catches both NaNs and Inf.
uint magnitudeBits(float2 v)
{
    uint2 bits=asuint(v)&0x7fffffffu;
    return max(bits.x,bits.y);
}
void checkInput(uint bits)
{
    if (bits>=0x7f800000u)
    {
        uint old;
        InterlockedOr(status[0],1,old);
    }
}

#if FFT_WIDE
// A contiguous transform owns the complete 2048-pair shared bank. The
// scheduler guarantees one butterfly per lane on each interior stage.
// All lanes finish reading before a register tuple overwrites the bank.
void wideStage(FFTParams p, uint id, uint lane, uint code, uint prev)
{
    uint n=stages==0 ? p.radix : size;
    uint mode=stages==0 ? p.flags : flags;
    uint r=max(1u,code&15u);
    uint span=prev*r;
    uint count=n/r;
    uint base=id*n;
    for (uint offset=0;offset<count;offset+=256)
    {
        uint k=offset+lane;
        uint j=k%prev;
        uint outBase=(k/prev)*span+j;
        float2 v[9];
        uint bits=0;
        [ForceUnroll]
        for (uint i=0;i<9;++i)
        {
            v[i]=0.f;
            if (i<r && k<count)
            {
                uint index=k+i*count;
                if (prev==1)
                {
                    v[i]=loadValue(p,base+index,n,mode);
                    if ((mode&256)!=0) bits=max(bits,magnitudeBits(v[i]));
                    if ((mode&64)!=0) v[i]=fftMultiply(v[i],phases[p.padded+index]);
                }
                else
                {
                    v[i]=fftGet(0,index);
                    if (i!=0) v[i]=fftMultiply(v[i],phases[p.root+i*j*(n/span)]);
                }
            }
        }
        if (prev==1 && (mode&256)!=0) checkInput(bits);
        fftButterfly(v,r,(mode&32)!=0 ? 1.f : -1.f);
        if (prev!=1 && span!=n) GroupMemoryBarrierWithGroupSync();
        [ForceUnroll]
        for (uint i=0;i<9;++i)
            if (i<r && k<count)
            {
                uint index=outBase+i*prev;
                if (span==n) storeValue(p,base+index,v[i],n,mode);
                else fftPut(index,v[i]);
            }
    }
}

[shader("compute")]
[numthreads(256,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    let p=params;
    uint id=fftGroup(p,group);
    if (id>=p.groups) return;
    if ((p.flags&512)!=0 && status[0]!=0) return;
    uint prev=1;
    uint codes=stages==0 ? p.aux : stages;
    [ForceUnroll]
    for (uint s=0; s<4; ++s)
    {
        uint code=(codes>>(4*s))&15;
        if (code!=0)
        {
            if (s!=0) GroupMemoryBarrierWithGroupSync();
            wideStage(p,id+p.base,lane,code,prev);
            prev*=code;
        }
    }
}
#else
// A task is one small DFT. Number the tasks so consecutive lanes visit neighboring
// columns even on the second and third axes. Intermediate banks interleave the rows.
void stageFFT(FFTParams p, uint id, uint lane, uint code, uint prev, uint bank)
{
    uint r = max(1u, code & 15u);
    uint span = prev*r;
    uint count = size/r;
    uint width = period/size;
    uint task = id*rows + lane%rows;
    uint col = task/stride%width;
    uint f = col%previous;
    uint start = task/(width*stride)*period*stride + task%stride;
    uint src = start + col*stride;
    uint dst = start + (col/previous*size*previous+f)*stride;
    float sign = (flags&32)!=0 ? 1.f : -1.f;

    for (uint t=lane; t<count*rows; t+=64)
    {
        if (task>=p.count/size) continue;
        uint k=t/rows;
        uint j=k%prev;
        uint outBase=(k/prev)*span+j;
        float2 v[9];
        uint bits=0;
        [ForceUnroll]
        for (uint i=0; i<9; ++i)
        {
            v[i]=0.f;
            if (i<r)
            {
                uint index=k+i*count;
                if (prev==1)
                {
                    v[i]=loadValue(p,src+index*width*stride,period,flags);
                    if ((flags&256)!=0) bits=max(bits,magnitudeBits(v[i]));
                    if ((flags&64)!=0)
                        v[i]=fftMultiply(v[i],phases[p.padded+col+index*width]);
                    if (previous>1 && (flags&16)!=0)
                        v[i]=fftMultiply(v[i],phases[p.root+index*f*(width/previous)]);
                }
                else
                {
                    v[i]=fftGet(bank,t+i*count*rows);
                    if (i!=0)
                        v[i]=fftMultiply(v[i],phases[p.root+i*j*(period/span)]);
                }
            }
        }
        if (prev==1 && (flags&256)!=0) checkInput(bits);
        fftButterfly(v,r,sign);
        [ForceUnroll]
        for (uint i=0; i<9; ++i)
            if (i<r)
            {
                uint index=outBase+i*prev;
                if (span==size)
                    storeValue(p,dst+index*previous*stride,v[i],period,flags);
                else
                    fftPut(1024-bank+index*rows+lane%rows,v[i]);
            }
    }
}

void portableBlock(FFTParams p, uint id, uint lane)
{
    uint width=p.length/p.radix;
    uint line=id/width,col=id%width;
    uint f=col%p.previous;
    uint step=p.length/(p.previous*p.radix);
    for(uint j=lane;j<p.radix;j+=64)
    {
        float2 a=loadValue(p,fftAt(line,col+j*width,p.length,p.stride),p.length,p.flags);
        if((p.flags&256)!=0) checkInput(magnitudeBits(a));
        if((p.flags&64)!=0)a=fftMultiply(a,phases[p.padded+col+j*width]);
        if(p.previous>1 && (p.flags&16)!=0)a=fftMultiply(a,phases[p.root+j*f*step]);
        fftPut(j,a);
    }
    uint bank=fftStockham(phases,p.root,p.length,p.radix,lane);
    for(uint j=lane;j<p.radix;j+=64)
    {
        uint k=(col/p.previous*p.radix+j)*p.previous+f;
        storeValue(p,fftAt(line,k,p.length,p.stride),fftGet(bank,j),p.length,p.flags);
    }
}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    let p=params;
    uint id=fftGroup(p,group);
    if (id>=p.groups) return;
    if ((p.flags&512)!=0 && status[0]!=0) return;
    id+=p.base;
    if (stages==0)
    {
        // Workgroups still cover the same tasks when an application omits specialization.
        uint batch=max(1u,p.reserved);
        for (uint k=0;k<batch && id*batch+k<p.count/p.radix;k++)
        {
            if (k>0) GroupMemoryBarrierWithGroupSync();
            portableBlock(p,id*batch+k,lane);
        }
        return;
    }
    uint prev=1;
    [ForceUnroll]
    for (uint s=0; s<4; ++s)
    {
        uint code=(stages>>(4*s))&15;
        if (code!=0)
        {
            if (s!=0) GroupMemoryBarrierWithGroupSync();
            stageFFT(p,id,lane,code,prev,(s%2)*1024);
            prev*=code;
        }
    }
}
#endif
