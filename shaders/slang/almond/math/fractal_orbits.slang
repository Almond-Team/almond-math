import almond.math.fractal_complex;

namespace almond
{
    public FractalState fractalRestore(RWStructuredBuffer<uint> src, uint i)
    {
        FractalState s;
        s.id=src[i]; s.status=src[i+1]; s.index=src[i+2]; s.derivativeStatus=src[i+3];
        s.z=asfloat(uint2(src[i+4],src[i+5])); s.previous=asfloat(uint2(src[i+6],src[i+7]));
        s.dz=asfloat(uint2(src[i+8],src[i+9])); s.dprevious=asfloat(uint2(src[i+10],src[i+11]));
        s.minimum=asfloat(src[i+12]); s.maximum=asfloat(src[i+13]);
        s.smoothIndex=asfloat(src[i+14]); s.potential=asfloat(src[i+15]);
        s.residual=asfloat(src[i+16]); s.ratio=asfloat(src[i+17]);
        s.basin=src[i+18]; s.channels=src[i+19]; s.transitions=src[i+20];
        if (src[i+21]!=1) s.status=7;
        return s;
    }

    void classify(FractalInput p, inout FractalState s)
    {
        if (s.status!=0) return;
        uint m=p.family;
        if (m>=14 && m<=16)
        {
            float2 one=float2(1,0);
            float2 f=fractalMul(s.z,s.z)-one;
            if (m==16) f=fractalMul(p.weight,f)-2*fractalMul(p.c,s.z);
            float residual=length(f);
            if (s.residual>0) s.ratio=residual/s.residual;
            s.residual=residual;
            if (residual<=p.tolerance && !(m==16 && any(p.c!=0) && length(2*s.z)<=p.tolerance))
            {
                s.status=1;
                if (length(s.z+one)<=sqrt(p.tolerance)) s.basin=0;
                else if (length(s.z-one)<=sqrt(p.tolerance)) s.basin=1;
            }
            return;
        }
        float radius=p.threshold;
        if (m<=6)
        {
            radius=2;
            if (m==1 || m==3)
                radius=(m==1 || p.degree==2) ? .5+sqrt(.25+length(p.c)) : max(2.f,length(p.c));
        }
        float magnitude=length(s.z);
        if (radius<=0 || magnitude<=radius) return;
        s.status=2;
        if (m<=6 && magnitude>1)
        {
            float d=(m==2 || m==3 || m==5) ? float(p.degree) : 2.f;
            s.smoothIndex=float(s.index)+1-log(log(magnitude))/log(d);
            s.potential=log(magnitude)*exp(-float(s.index)*log(d));
        }
    }

    public void fractalAdvance(FractalInput p, uint limit, bool first, inout FractalState s)
    {
        if (first) classify(p,s);
        while (s.status==0 && s.index<limit)
        {
            fractalStep(p,s);
            classify(p,s);
        }
    }

    // Half-open bands of escape indices. No terminal or initial point contributes.
    public void fractalReplay(StructuredBuffer<uint> input, RWStructuredBuffer<uint> dst,
                              FractalInput p, FractalState result)
    {
        if (p.family!=0 || result.status!=2) return;
        uint channel=result.index<input[10] ? 0 : (result.index<input[11] ? 1 : 2);
        uint width=input[8], height=input[9], base=input[6];
        float2 origin=fractalPair(input,12), scale=fractalPair(input,14);
        float2 z=p.z;
        for (uint k=1; k<result.index; ++k)
        {
            z=fractalMul(z,z)+p.c;
            float2 cell=floor((z-origin)*scale);
            if (all(cell>=0) && all(cell<float2(width,height)))
            {
                uint index=base+uint(cell.x)+width*(uint(cell.y)+height*channel);
                uint old;
                InterlockedAdd(dst[index],1,old);
                if (old==0xffffffff) InterlockedOr(dst[base+input[7]],1);
            }
        }
    }
}
