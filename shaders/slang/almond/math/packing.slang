import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;

namespace almond
{
    public uint halfBits(float x)
    {
        uint u=asuint(x), a=u&0x7fffffffu, s=(u>>16)&0x8000u;
        uint e=a>>23;
        if(a>0x7f800000u) return 0x7e00u;
        if(e>142) return s|0x7c00u;
        if(e<102) return s;
        uint m=(a&0x7fffffu)|0x800000u;
        uint shift=e<113 ? 126-e : 13;
        uint midpoint=1u<<(shift-1);
        uint rounded=(m+midpoint-1+((m>>shift)&1u))>>shift;
        return s|(((max(e,113u)-113u)<<10)+rounded);
    }
    public float expandHalf(uint code)
    {
        uint s=(code&0x8000u)<<16;
        uint e=(code>>10)&31, m=code&1023;
        if(e==31) return asfloat(m==0?s|0x7f800000u:0x7fc00000u);
        if(e==0) return asfloat(s|asuint(float(m)*0x1p-24f));
        return asfloat(s|((e+112u)<<23)|(m<<13));
    }
    public uint packHalf2x16(float2 v){return halfBits(v.x)|(halfBits(v.y)<<16);}
    public float2 unpackHalf2x16(uint word){return float2(expandHalf(word),expandHalf(word>>16));}

    public uint packBfloatBits2x16(uint2 codes)
    {
        return (codes.x&65535u)|(codes.y<<16);
    }
    public uint2 unpackBfloatBits2x16(uint word){return uint2(word&65535u,word>>16);}
    public uint bfloatBits(float x)
    {
        uint u=asuint(x);
        if((u&0x7fffffffu)>0x7f800000u) return 0x7fc0u;
        return (u+0x7fffu+((u>>16)&1u))>>16;
    }
    public float expandBfloat(uint code)
    {
        return asfloat((code&0x7fffu)>0x7f80u ? 0x7fc00000u : code<<16);
    }
    public uint packBfloat2x16(float2 v){return packBfloatBits2x16(uint2(bfloatBits(v.x),bfloatBits(v.y)));}
    public float2 unpackBfloat2x16(uint word)
    {
        uint2 codes=unpackBfloatBits2x16(word);
        return float2(expandBfloat(codes.x),expandBfloat(codes.y));
    }

    // Exact 24 by 16 bit significand product in two words. Keep guard and sticky bits.
    uint quantize(float x,uint limit)
    {
        uint a=asuint(x)&0x7fffffffu;
        if(a>=0x3f800000u) return limit;
        uint e=a>>23;
        if(e<110) return 0;
        uint m=(a&0x7fffffu)|0x800000u;
        uint lo=(m&0xffffu)*limit;
        uint hi=(m>>16)*limit+(lo>>16);
        uint shift=134u-e;
        uint value=hi>>shift;
        uint halfway=1u<<(shift-1);
        uint rest=hi&((1u<<shift)-1);
        if(rest>halfway || (rest==halfway && ((lo&65535u)!=0 || (value&1u)!=0))) ++value;
        return value;
    }
    public Checked<uint> packNormalized<let N:int>(vector<float,N> v,bool signedValue)
    {
        if(N!=2 && N!=4) return {0,Status.invalid};
        uint b=32/N, mask=(1u<<b)-1, word=0;
        uint limit=signedValue?mask>>1:mask;
        for(int i=0;i<N;++i){
            if(!finite(v[i])) return {0,Status.nonFinite};
            uint q=quantize(v[i],limit);
            if(v[i]<0) q=signedValue ? 0u-q : 0;
            word|=(q&mask)<<(i*b);
        }
        return {word,Status.ok};
    }
    public vector<float,N> unpackNormalized<let N:int>(uint word,bool signedValue)
    {
        vector<float,N> v;
        uint b=32/N,mask=(1u<<b)-1;
        for(int i=0;i<N;++i){
            uint q=(word>>(i*b))&mask;
            int value=q>mask/2?int(q)-int(mask+1):int(q);
            v[i]=signedValue?max(-1.f,float(value)/float(mask>>1)):float(q)/float(mask);
        }
        return v;
    }
    float2 foldOct(float2 p)
    {
        return (1.f-abs(p.yx))*float2(p.x<0?-1:1,p.y<0?-1:1);
    }
    public Checked<uint> packOct(float3 v)
    {
        let n=tryNormalize(v);
        if(n.status!=Status.ok) return {0,n.status};
        float2 p=n.value.xy/dot(abs(n.value),float3(1));
        return packNormalized(n.value.z<0?foldOct(p):p,true);
    }
    public float3 unpackOct(uint word)
    {
        float2 p=unpackNormalized<2>(word,true);
        float z=1.f-abs(p.x)-abs(p.y);
        return tryNormalize(float3(z<0?foldOct(p):p,z)).value;
    }
}
