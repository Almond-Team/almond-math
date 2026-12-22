namespace almond
{
    // One coefficient of project_support(x*x+c) for an orthonormal Euclidean basis.
    public float fractalCliffordSquare(StructuredBuffer<uint> src,uint masks,uint x,uint n,uint row,float c)
    {
        float value=c;
        for(uint i=0;i<n;++i)
        {
            uint a=src[masks+i], b=a^src[masks+row];
            uint swaps=0;
            for(uint bits=a>>1;bits!=0;bits>>=1) swaps+=countbits(bits&b);
            for(uint j=0;j<n;++j)
                if(src[masks+j]==b)
                {
                    float term=asfloat(src[x+i])*asfloat(src[x+j]);
                    value+=((swaps&1)!=0)?-term:term;
                    break;
                }
        }
        return value;
    }
}
