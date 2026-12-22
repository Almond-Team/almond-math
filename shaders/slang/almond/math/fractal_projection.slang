namespace almond
{
    // One origin in ambient space. Displacements use the zero origin.
    public float fractalAxis(StructuredBuffer<uint> src, uint base, uint sampleStart, uint row)
    {
        uint columns=src[base+2], dr=src[base+3], dc=src[base+4];
        bool embed=src[base+5]!=0;
        float value=embed?asfloat(src[base+8+row]):0.0;
        for(uint k=0;k<columns;++k)
        {
            float x=asfloat(src[sampleStart+k]);
            if(!embed) x-=asfloat(src[base+8+k]);
            value+=asfloat(src[base+16+row*dr+k*dc])*x;
        }
        return value;
    }
}
