import almond.math.types;

namespace almond
{
    public uint hash32v1(uint key)
    {
        key=(key^(key>>16))*0x85ebca6bu;
        key=(key^(key>>13))*0xc2b2ae35u;
        return key^(key>>16);
    }
    public uint sampleWord(uint4 key)
    {
        uint h=0x9e3779b9u;
        for(int i=0;i<4;++i) h=hash32v1(h^key[i]);
        return h;
    }
    public float unitInterval(uint word){return float(word>>8)*0x1p-24f;}
    public Checked<float> radicalInverse(uint i,uint base)
    {
        if(base<2) return {0.f,Status.invalid};
        float r=0, factor=1.f/float(base);
        while(i!=0){
            r+=float(i%base)*factor;
            i/=base;
            factor/=float(base);
        }
        return {min(r,asfloat(0x3f7fffffu)),Status.ok};
    }
    public Checked<float2> hammersley(uint i,uint n)
    {
        if(i>=n) return {float2(0),Status.invalid};
        return {float2(min(float(i)/float(n),asfloat(0x3f7fffffu)),radicalInverse(i,2).value),Status.ok};
    }
    public float2 halton2(uint i){return float2(radicalInverse(i,2).value,radicalInverse(i,3).value);}
    public float3 halton3(uint i){return float3(halton2(i),radicalInverse(i,5).value);}
    public uint2 sobolWords(uint i)
    {
        uint g=i^(i>>1), y=0x80000000u;
        uint2 r=uint2(0);
        for(uint j=0;j<32;++j){
            if(((g>>j)&1u)!=0) r^=uint2(0x80000000u>>j,y);
            y^=y>>1;
        }
        return r;
    }
    public float2 sobol2(uint i){let w=sobolWords(i);return float2(unitInterval(w.x),unitInterval(w.y));}
    public Checked<uint> blueAddress(uint3 dims,uint3 index,uint bytes)
    {
        if(any(dims==0)) return {0,Status.invalid};
        if(bytes/dims.x/dims.y<dims.z) return {0,Status.outOfRange};
        uint3 p=index%dims;
        return {p.x+dims.x*(p.y+p.z*dims.y),Status.ok};
    }
    public float blueValue(uint octet){return (float(octet&255u)+.5f)/256.f;}
    public Checked<float> blueNoise(StructuredBuffer<uint> words,uint3 dims,uint3 index,uint bytes)
    {
        uint length,stride;
        words.GetDimensions(length,stride);
        if(bytes/4+uint(bytes%4!=0)>length) return {0.f,Status.outOfRange};
        let address=blueAddress(dims,index,bytes);
        if(address.status!=Status.ok) return {0.f,address.status};
        uint i=address.value;
        return {blueValue(words[i/4]>>(8*(i%4))),Status.ok};
    }
}
