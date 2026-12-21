import almond.math.harmonics;
import almond.math.types;

namespace almond
{
    // Blocks of widths 1,3,5,7 start at words 0,1,10,35.
    public Checked<RealSH> rotateSH(StructuredBuffer<uint> blocks,uint start,uint degree,RealSH c)
    {
        RealSH result;
        for(uint i=0;i<16;++i)result.values[i]=0.f;
        uint words,stride;
        blocks.GetDimensions(words,stride);
        if(degree>3||start>words)return {result,Status.outOfRange};
        uint size=(degree+1)*(2*degree+1)*(2*degree+3)/3;
        if(size>words-start)return {result,Status.outOfRange};
        for(uint l=0;l<=degree;l++)
        {
            uint n=2*l+1;
            for(uint row=0;row<n;row++)
            {
                float y=0.f;
                for(uint col=0;col<n;col++)
                    y+=asfloat(blocks[start+row*n+col])*c.values[l*l+col];
                if(!isfinite(y))return {result,Status.nonFinite};
                result.values[l*l+row]=y;
            }
            start+=n*n;
        }
        return {result,Status.ok};
    }
}
