import almond.math.philox;
namespace almond
{
    public struct BinaryChain {public uint id; public uint step; public uint state;}
    public IntegerDraw binaryTransition(inout BinaryChain chain, uint2 stream, uint up, uint down, uint budget)
    {
        if (chain.state>1 || up>10 || down>10) return {0,0,1};
        if (chain.step==0xffffffffu) return {0,0,2};
        IntegerDraw draw=uniformBelow(stream,uint4(chain.id,chain.step,0,0),3221225470u,budget);
        if(draw.error==0)
        {
            chain.state^=uint((draw.value%10)<(chain.state!=0?down:up));
            chain.step++;
        }
        return draw;
    }
}
