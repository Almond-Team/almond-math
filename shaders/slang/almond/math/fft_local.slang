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

    // Register butterflies for the block kernel. Sign is -1 for a forward DFT.
    float2 quarterTurn(float2 v, float sign)
    {
        return float2(-v.y, v.x)*sign;
    }

    void butterfly4(inout float2 a, inout float2 b, inout float2 c, inout float2 d, float sign)
    {
        float2 ac = a+c, bd = b+d;
        float2 x = a-c, y = quarterTurn(b-d, sign);
        a = ac+bd;
        b = x+y;
        c = ac-bd;
        d = x-y;
    }

    void butterfly3(inout float2 a, inout float2 b, inout float2 c, float sign)
    {
        float2 sum=b+c, diff=quarterTurn(b-c,sign)*0.8660254037844386f;
        float2 mid=a-0.5f*sum;
        a+=sum; b=mid+diff; c=mid-diff;
    }

    // Opposite frequencies share the cosine terms. The sine terms have opposite signs.
    public void fftButterfly(inout float2 v[9], uint r, float sign)
    {
        if (r==2)
        {
            float2 a = v[0];
            v[0] = a+v[1];
            v[1] = a-v[1];
        }
        else if (r==4)
            butterfly4(v[0],v[1],v[2],v[3],sign);
        else if (r==8)
        {
            butterfly4(v[0],v[2],v[4],v[6],sign);
            butterfly4(v[1],v[3],v[5],v[7],sign);
            float2 a=v[0], b=v[2], c=v[4], d=v[6];
            float2 e=v[1], f=(v[3]+quarterTurn(v[3],sign))*0.7071067811865475f;
            float2 g=quarterTurn(v[5],sign), h=(quarterTurn(v[7],sign)-v[7])*0.7071067811865475f;
            v[0]=a+e; v[1]=b+f; v[2]=c+g; v[3]=d+h;
            v[4]=a-e; v[5]=b-f; v[6]=c-g; v[7]=d-h;
        }
        else if (r==9)
        {
            // Three interleaved DFTs, rotations by W9, W9^2 and W9^4, then a 3x3 transpose.
            butterfly3(v[0],v[3],v[6],sign);
            butterfly3(v[1],v[4],v[7],sign);
            butterfly3(v[2],v[5],v[8],sign);
            float2 w1=float2(0.766044443118978f,sign*0.6427876096865394f);
            float2 w2=float2(0.1736481776669304f,sign*0.984807753012208f);
            float2 w4=float2(-0.9396926207859084f,sign*0.3420201433256687f);
            v[4]=fftMultiply(v[4],w1);
            v[5]=fftMultiply(v[5],w2);
            v[7]=fftMultiply(v[7],w2);
            v[8]=fftMultiply(v[8],w4);
            butterfly3(v[0],v[1],v[2],sign);
            butterfly3(v[3],v[4],v[5],sign);
            butterfly3(v[6],v[7],v[8],sign);
            float2 b=v[1], c=v[2], f=v[5];
            v[1]=v[3]; v[2]=v[6]; v[5]=v[7];
            v[3]=b; v[6]=c; v[7]=f;
        }
        else if (r==3)
            butterfly3(v[0],v[1],v[2],sign);
        else if (r==6)
        {
            butterfly3(v[0],v[2],v[4],sign);
            butterfly3(v[1],v[3],v[5],sign);
            float2 a=v[0], b=v[2], c=v[4], d=v[1];
            float2 e=0.5f*v[3]+quarterTurn(v[3],sign)*0.8660254037844386f;
            float2 f=-0.5f*v[5]+quarterTurn(v[5],sign)*0.8660254037844386f;
            v[0]=a+d; v[1]=b+e; v[2]=c+f;
            v[3]=a-d; v[4]=b-e; v[5]=c-f;
        }
        else if (r==5)
        {
            float2 a=v[1]+v[4], b=v[2]+v[3];
            float2 d=quarterTurn(v[1]-v[4],sign), e=quarterTurn(v[2]-v[3],sign);
            float2 mid=v[0]-0.25f*(a+b), diff=0.5590169943749474f*(a-b);
            float2 y1=0.9510565162951536f*d+0.5877852522924731f*e;
            float2 y2=0.5877852522924731f*d-0.9510565162951536f*e;
            v[0]+=a+b;
            v[1]=mid+diff+y1; v[4]=mid+diff-y1;
            v[2]=mid-diff+y2; v[3]=mid-diff-y2;
        }
        else // 7
        {
            const float c1=0.6234898018587335f, c2=-0.2225209339563144f, c3=-0.9009688679024191f;
            const float s1=0.7818314824680298f, s2=0.9749279121818236f, s3=0.4338837391175581f;
            float2 a=v[1]+v[6], b=v[2]+v[5], c=v[3]+v[4];
            float2 d=quarterTurn(v[1]-v[6],sign);
            float2 e=quarterTurn(v[2]-v[5],sign);
            float2 f=quarterTurn(v[3]-v[4],sign);
            float2 x1=v[0]+c1*a+c2*b+c3*c, y1=s1*d+s2*e+s3*f;
            float2 x2=v[0]+c2*a+c3*b+c1*c, y2=s2*d-s3*e-s1*f;
            float2 x3=v[0]+c3*a+c1*b+c2*c, y3=s3*d-s1*e+s2*f;
            v[0]+=a+b+c;
            v[1]=x1+y1; v[6]=x1-y1;
            v[2]=x2+y2; v[5]=x2-y2;
            v[3]=x3+y3; v[4]=x3-y3;
        }
    }
}
