import almond.math.fft_dispatch;
import almond.math.fft_local;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
[[vk::binding(2,0)]] StructuredBuffer<float2> table;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
[[vk::push_constant]] FFTParams params;
[[vk::constant_id(0)]] const uint transferOp = 0xffffffffu;
[[vk::constant_id(1)]] const uint columns = 0;
[[vk::constant_id(2)]] const uint rows = 0;
[[vk::constant_id(3)]] const uint slices = 0;
[[vk::constant_id(4)]] const uint transferFlags = 0;

float2 loadPair(uint i) {return asfloat(uint2(inputs[2*i],inputs[2*i+1]));}
void storePair(uint i,float2 v) {outputs[2*i]=asuint(v.x);outputs[2*i+1]=asuint(v.y);}
float2 conjugated(float2 v){return float2(v.x,-v.y);}
void report(uint code){uint old;InterlockedOr(status[0],code,old);}

// For Z = FFT(a + i b), recover the two real-input spectra from Z(k) and conj(Z(-k)).
// On inverse, y/z have already returned to spatial rows. Rebuild the complex x transform.
void convertRows(FFTParams p, uint i, uint kind)
{
    uint pitch = p.x/2+1;
    if (kind==1)
    {
        uint row=i/pitch, k=i%pitch;
        uint base=(row/2)*p.x;
        float2 z=loadPair(base+k);
        float2 mirror=conjugated(loadPair(base+(k==0 ? 0 : p.x-k)));
        float2 diff=z-mirror;
        storePair(i,0.5f*((row&1)==0 ? z+mirror : float2(diff.y,-diff.x)));
    }
    else
    {
        uint row=2*(i/p.x), k=i%p.x;
        bool negative=k>p.x/2;
        uint src=row*pitch+(negative ? p.x-k : k);
        float2 a=loadPair(src), b=0.f;
        if ((row+1)*p.x<p.aux) b=loadPair(src+pitch);
        if (negative) { a=conjugated(a); b=conjugated(b); }
        if (k==0 || k*2==p.x) { a.y=0.f; b.y=0.f; }
        storePair(i,a+float2(-b.y,b.x));
    }
}

// One even real line is a complex transform of the even and odd samples.
// Reconstruct both endpoint bins from Z(0). Inverse packing supplies the
// factor of two needed when the plan normalizes by the original real length.
void evenLine(FFTParams p, uint i)
{
    uint m=p.x/2;
    if (p.op==1)
    {
        float2 a=loadPair(i);
        if (!all(isfinite(a))) report(1);
        if ((p.flags&3)==2)
        {
            float2 b=conjugated(loadPair(m-i));
            if (i==0)
            {
                if (!all(isfinite(b))) report(1);
                if ((p.flags&8)==0 && !(abs(a.y)<=asfloat(p.tolerance) && abs(b.y)<=asfloat(p.tolerance)))
                    report(2);
                a.y=0.f;
                b.y=0.f;
            }
            float2 d=fftMultiply(a-b,table[p.root+i]);
            a=a+b+float2(-d.y,d.x);
        }
        storePair(i,a);
    }
    else if (status[0]==0)
    {
        float2 a=loadPair(i==m ? 0 : i);
        if ((p.flags&3)==1)
        {
            float2 b=conjugated(loadPair(i==0 ? 0 : m-i));
            float2 d=fftMultiply(a-b,table[p.root+i]);
            a=0.5f*(a+b+float2(d.y,-d.x));
            if (i==0 || i==m) a.y=0.f;
        }
        storePair(i,a*asfloat(p.scale));
    }
}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    FFTParams p=params;
    if (transferOp!=0xffffffffu) p.op=transferOp;
    // Constant divisors let the driver simplify row, slab and conjugate indices.
    if (columns!=0 && rows!=0 && slices!=0)
    {
        p.x=columns;
        p.y=rows;
        p.z=slices;
        p.flags=transferFlags;
    }
    uint id=fftGroup(p,group);
    if(id>=p.groups)return;
    uint i=(id+p.base)*64+lane;
    if(p.op==0){if(i==0)status[0]=0;return;}
    if(i>=p.count)return;
    uint kind=p.flags&3;
    if((p.flags&4096)!=0 && (p.op==1 || p.op==8)) {evenLine(p,i);return;}
    if(p.op==10)
    {
        float2 v=float2(asfloat(inputs[0]),0.f);
        if(kind!=1) v.y=asfloat(inputs[1]);
        uint error=all(isfinite(v)) ? 0u : 1u;
        if(kind==2 && (p.flags&8)==0 && !(abs(v.y)<=asfloat(p.tolerance))) error|=2;
        status[0]=error;
        if(!error)
        {
            outputs[0]=asuint(v.x);
            if(kind!=2) outputs[1]=asuint(v.y);
        }
        return;
    }
    // The usual packed layout does not need a logical coordinate decomposition.
    bool dense = p.sx==1 && p.sy==p.x && p.sz==p.x*p.y && p.sb==p.x*p.y*p.z;
    bool compact=(p.flags&128)!=0;
    FFTParams stored=p;
    if (compact) stored.x=p.x/2+1;
    if (p.op==9)
    {
        convertRows(p,i,kind);
    }
    else if (p.op==1 && compact && kind==1)
    {
        uint j=i+(i/p.x)*p.x;
        float2 value=float2(asfloat(inputs[j]),0.f);
        if (j+p.x<p.aux) value.y=asfloat(inputs[j+p.x]);
        if (!all(isfinite(value))) report(1);
        storePair(i,value);
    }
    else if(p.op==1 && kind!=2 && dense)
    {
        float2 value;
        if(kind==1)value=float2(asfloat(inputs[i]),0.f);
        else value=loadPair(i);
        if(!all(isfinite(value)))report(1);
        storePair(i,value);
    }
    else if(p.op==1)
    {
        uint4 v=fftCoord(stored,i);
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
    else if(p.op==8 && compact && kind==2)
    {
        if(status[0]!=0)return;
        uint j=i+(i/p.x)*p.x;
        float2 value=loadPair(i)*asfloat(p.scale);
        outputs[j]=asuint(value.x);
        if(j+p.x<p.aux)outputs[j+p.x]=asuint(value.y);
    }
    else if(p.op==8 && kind!=1 && dense)
    {
        if(status[0]!=0)return;
        if(kind==2)outputs[i]=asuint(asfloat(inputs[2*i])*asfloat(p.scale));
        else storePair(i,loadPair(i)*asfloat(p.scale));
    }
    else if(p.op==8 && status[0]==0)
    {
        uint4 v=fftCoord(stored,i);
        if(kind==1 && v.x>p.x/2)return;
        uint dst=fftAddress(p,v);
        float2 value=loadPair(i)*asfloat(p.scale);
        if(kind==1 && (v.x==0||v.x*2==p.x))
        {
            uint4 partner=fftOpposite(p,v);
            uint j=((partner.w*p.z+partner.z)*p.y+partner.y)*stored.x+partner.x;
            if(i==j)value.y=0.f;
            else if(i>j)value=conjugated(loadPair(j))*asfloat(p.scale);
        }
        if(kind==2)outputs[dst]=asuint(value.x);
        else storePair(dst,value);
    }
}
