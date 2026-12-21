import almond.math.harmonics;
import almond.math.types;
import almond.math.polarization;

namespace almond
{
    // Fixed L3 carrier. I[16], V[16], real[12], imaginary[12].
    public struct PSH { public float values[56]; }
    public struct PSHBasis
    {
        public WaveFrame frame;
        public RealSH scalar;
        public float2 spin[12];
    }

    float2 spinProduct(float2 a, float2 b)
    {
        return float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
    }

    public Checked<PSHBasis> pshBasis(WaveFrame f, uint degree)
    {
        PSHBasis b;
        b.frame=f;
        let y=shBasis(f.d,degree);
        b.scalar=y.value;
        for(uint i=0;i<12;i++)b.spin[i]=float2(0,0);
        if(y.status!=Status.ok)return {b,y.status};
        if(!validWaveFrame(f))return {b,Status.invalid};
        if(degree<2)return {b,Status.ok};
        // Hessian contracted twice with a+i b. Its trace vanishes even at a pole.
        float2 u=float2(f.a.x,f.b.x),v=float2(f.a.y,f.b.y),w=float2(f.a.z,f.b.z);
        float2 uv=spinProduct(u,v),vw=spinProduct(v,w),uw=spinProduct(u,w);
        float2 ww=spinProduct(w,w),diff=spinProduct(u,u)-spinProduct(v,v);
        const float h=1.f/sqrt(24.f);
        b.spin[0]=h*2.185096861184158f*uv;
        b.spin[1]=-h*2.185096861184158f*vw;
        b.spin[2]=h*1.89234939151512f*ww;
        b.spin[3]=-h*2.185096861184158f*uw;
        b.spin[4]=h*1.092548430592079f*diff;
        if(degree==3)
        {
            float x=f.d.x,y0=f.d.y,z=f.d.z;
            const float g=1.f/sqrt(120.f);
            b.spin[5]=-g*3.540261539559861f*(y0*diff+2.f*x*uv);
            b.spin[6]=g*5.781222885281108f*(x*vw+y0*uw+z*uv);
            b.spin[7]=-g*4.570457994644658f*(y0*ww+2.f*z*vw);
            b.spin[8]=g*11.19528997770346f*z*ww;
            b.spin[9]=-g*4.570457994644658f*(x*ww+2.f*z*uw);
            b.spin[10]=g*2.890611442640554f*(z*diff+2.f*(x*uw-y0*vw));
            b.spin[11]=-g*3.540261539559861f*(x*diff-2.f*y0*uv);
        }
        return {b,Status.ok};
    }

    public Checked<Stokes> evaluatePSH(PSH c, PSHBasis b)
    {
        float4 v=0.f;
        for(uint k=0;k<16;k++)v.xw+=b.scalar.values[k]*float2(c.values[k],c.values[16+k]);
        for(uint k=0;k<12;k++)v.yz+=spinProduct(b.spin[k],float2(c.values[32+k],c.values[44+k]));
        Stokes result={b.frame,v};
        return {result,all(isfinite(v))?Status.ok:Status.nonFinite};
    }

    public Checked<PSH> accumulatePSH(PSH c, PSHBasis b, Stokes sampleValue, float weight)
    {
        if(!(weight>=0.f)||!isfinite(weight)||!validWaveFrame(sampleValue.frame)||
            !waveFrameMatches(sampleValue.frame,b.frame))return {c,Status.invalid};
        PSH result=c;
        for(uint k=0;k<16;k++)
        {
            float2 sv=b.scalar.values[k]*weight*sampleValue.iquv.xw;
            result.values[k]+=sv.x;
            result.values[16+k]+=sv.y;
        }
        for(uint k=0;k<12;k++)
        {
            float2 p=spinProduct(b.spin[k]*float2(1,-1),sampleValue.iquv.yz)*weight;
            result.values[32+k]+=p.x;
            result.values[44+k]+=p.y;
        }
        for(uint k=0;k<56;k++)if(!isfinite(result.values[k]))return {c,Status.nonFinite};
        return {result,Status.ok};
    }

    public Checked<PSH> rotatePSH(StructuredBuffer<uint> blocks,uint start,uint degree,PSH c)
    {
        uint words,stride;
        blocks.GetDimensions(words,stride);
        if(degree>3||start>words)return {c,Status.outOfRange};
        uint size=(degree+1)*(2*degree+1)*(2*degree+3)/3;
        if(size>words-start)return {c,Status.outOfRange};
        PSH result;
        for(uint k=0;k<56;k++)result.values[k]=0.f;
        for(uint l=0;l<=degree;l++)
        {
            uint width=2*l+1;
            for(uint row=0;row<width;row++)
            {
                float4 v=0.f;
                for(uint col=0;col<width;col++)
                {
                    uint i=l*l+col;
                    float4 x=float4(c.values[i],c.values[i+16],0.f,0.f);
                    if(l>=2)x.zw=float2(c.values[i+28],c.values[i+40]);
                    v+=asfloat(blocks[start+row*width+col])*x;
                }
                if(!all(isfinite(v)))return {c,Status.nonFinite};
                uint j=l*l+row;
                result.values[j]=v.x;
                result.values[j+16]=v.y;
                if(l>=2)
                {
                    result.values[j+28]=v.z;
                    result.values[j+40]=v.w;
                }
            }
            start+=width*width;
        }
        return {result,Status.ok};
    }
}
