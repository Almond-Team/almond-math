namespace almond
{
    groupshared float2 fftBank[2048];

    public float2 fftMultiply(float2 a, float2 b)
    {
        return float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
    }

    public void fftPut(uint index, float2 value) { fftBank[index]=value; }
    public float2 fftGet(uint bank, uint index) { return fftBank[bank+index]; }

    // One row per group. The caller guarantees 1 <= size <= 1024 and whole-group participation.
    // The local table is sampled from the full-period table, with the sign already encoded.
    public uint fftStockham(StructuredBuffer<float2> table, uint start, uint period, uint size, uint lane)
    {
        uint bank=0;
        GroupMemoryBarrierWithGroupSync();
        for(uint prev=1;prev<size;)
        {
            uint remaining=size/prev;
            uint r=remaining%2==0?2:remaining%3==0?3:remaining%5==0?5:remaining%7==0?7:remaining;
            uint length=prev*r;
            uint count=size/r;
            for(uint k=lane;k<count;k+=64)
            {
                uint f=k%prev;
                uint outBase=(k/prev)*length+f;
                float2 a=fftBank[bank+k];
                if(r==2)
                {
                    float2 b=fftMultiply(fftBank[bank+k+count],table[start+f*(period/length)]);
                    fftBank[(1024-bank)+outBase]=a+b;
                    fftBank[(1024-bank)+outBase+prev]=a-b;
                }
                else
                {
                    for(uint row=0;row<r;row++)
                    {
                        float2 v=a;
                        for(uint j=1;j<r;j++)
                        {
                            uint phase=(j*(f+prev*row)%length)*(period/length);
                            v+=fftMultiply(fftBank[bank+k+count*j],table[start+phase]);
                        }
                        fftBank[(1024-bank)+outBase+prev*row]=v;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            bank=1024-bank;
            prev=length;
        }
        return bank;
    }
}
