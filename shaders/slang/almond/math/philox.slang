namespace almond
{
    // 16-bit partial products avoid a shaderInt64 requirement.
    uint highWord(uint a, uint b)
    {
        uint x=a & 65535u, y=b & 65535u;
        uint u=a>>16, v=b>>16;
        uint t=u*y+((x*y)>>16);
        return u*v+(t>>16)+(((t&65535u)+x*v)>>16);
    }

    public uint4 philox4x32_10(uint4 counter, uint2 key)
    {
        [unroll]
        for (uint r=0; r<10; ++r)
        {
            uint a=counter.x, b=counter.z;
            counter=uint4(highWord(b,0xcd9e8d57u)^counter.y^key.x,b*0xcd9e8d57u,
                          highWord(a,0xd2511f53u)^counter.w^key.y,a*0xd2511f53u);
            key+=uint2(0x9e3779b9u,0xbb67ae85u);
        }
        return counter;
    }

    public uint philoxWord(uint2 key, uint4 address)
    {
        uint lane=address.z&3u;
        address.z>>=2u;
        return philox4x32_10(address,key)[lane];
    }

    public float openUnitInterval(uint word)
    {
        return (float(word>>9)+0.5f)*(1.0f/8388608.0f);
    }

    public struct IntegerDraw { public uint value; public uint attempts; public uint error; }

    public IntegerDraw uniformBelow(uint2 key, uint4 address, uint bound, uint budget)
    {
        if (bound==0) return {0,0,1};
        if (budget!=0 && budget-1>0xffffffffu-address.w) return {0,0,2};
        uint skip=(0u-bound)%bound;
        for (uint i=0; i<budget; ++i)
        {
            uint4 at=address;
            at.w+=i;
            uint x=philoxWord(key,at);
            if (x>=skip) return {x%bound,i+1,0};
        }
        return {0,0,3};
    }
}
