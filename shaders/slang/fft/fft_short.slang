import almond.math.fft_dispatch;
import almond.math.fft_local;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
[[vk::binding(2,0)]] StructuredBuffer<float2> phases;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
[[vk::push_constant]] FFTParams params;
[[vk::constant_id(0)]] const uint lengthKey = 1;
[[vk::constant_id(4)]] const uint modeKey = 0;
[[vk::constant_id(5)]] const uint tileKey = 0;

groupshared float2 values[1024];
groupshared uint error;

// One dense transform per dispatch. All lanes finish validation and all
// input reads before the first output store, even with exact aliasing.
[shader("compute")]
[numthreads(256,1,1)]
void main(uint lane:SV_GroupIndex)
{
    let p=params;
    uint n=tileKey!=0 ? lengthKey : p.length;
    uint mode=tileKey!=0 ? modeKey : p.flags;
    uint kind=mode&3;
    uint codes=tileKey!=0 ? tileKey : p.aux;
    if (lane==0) error=0;
    GroupMemoryBarrierWithGroupSync();
    uint invalid=0;
    for (uint j=lane;j<n;j+=256)
    {
        bool mirrored=kind==2 && j>n/2;
        uint k=mirrored ? n-j : j;
        float2 v;
        if (kind==1)
            v=float2(asfloat(inputs[k]),0.f);
        else
            v=asfloat(uint2(inputs[2*k],inputs[2*k+1]));
        if (!all(isfinite(v))) invalid|=1;
        if (kind==2 && (mode&8)==0 && (k==0 || k*2==n) && !(abs(v.y)<=asfloat(p.tolerance))) invalid|=2;
        if (mirrored) v.y=-v.y;
        values[j]=v;
    }
    if (invalid!=0) { uint old; InterlockedOr(error,invalid,old); }
    GroupMemoryBarrierWithGroupSync();
    if (lane==0) status[0]=error;
    if (error!=0) return;

    uint prev=1;
    [ForceUnroll]
    for (uint s=0; s<4; ++s)
    {
        uint r=(codes>>(4*s))&15;
        if (r!=0)
        {
            uint count=n/r;
            uint span=prev*r;
            uint f=lane%prev;
            float2 v[9];
            [ForceUnroll]
            for (uint i=0;i<9;++i)
            {
                v[i]=0.f;
                if (lane<count && i<r)
                {
                    v[i]=values[lane+i*count];
                    if (i!=0 && prev!=1) v[i]=fftMultiply(v[i],phases[i*f*(n/span)]);
                }
            }
            fftButterfly(v,r,(mode&32)!=0 ? 1.f : -1.f);
            GroupMemoryBarrierWithGroupSync();
            [ForceUnroll]
            for (uint i=0;i<9;++i)
                if (lane<count && i<r)
                {
                    uint j=(lane/prev)*span+f+i*prev;
                    if (span!=n) values[j]=v[i];
                    else if (kind==2) outputs[j]=asuint(v[i].x*asfloat(p.scale));
                    else if (kind==0 || j<=n/2)
                    {
                        float2 z=v[i]*asfloat(p.scale);
                        if (kind==1 && (j==0 || j*2==n)) z.y=0.f;
                        outputs[2*j]=asuint(z.x);
                        outputs[2*j+1]=asuint(z.y);
                    }
                }
            GroupMemoryBarrierWithGroupSync();
            prev=span;
        }
    }
}
