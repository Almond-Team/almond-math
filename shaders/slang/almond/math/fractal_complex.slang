namespace almond
{
    // ABI v1. A local step never decides whether its caller should take another step.
    public struct FractalInput
    {
        public uint family, id, degree, channels;
        public float2 z, previous, c, weight, pole, dz, dprevious, dc;
        public float threshold, tolerance;
    }

    public struct FractalState
    {
        public uint id, status, index, derivativeStatus;
        public float2 z, previous, dz, dprevious;
        public float minimum, maximum, smoothIndex, potential, residual, ratio;
        public uint basin, channels, transitions;
    }

    public float2 fractalPair(StructuredBuffer<uint> src, uint i)
    {
        return float2(asfloat(src[i]), asfloat(src[i+1]));
    }

    public FractalInput fractalInput(StructuredBuffer<uint> src, uint i)
    {
        FractalInput p;
        p.family = src[i]; p.id = src[i+1]; p.degree = src[i+2]; p.channels = src[i+3];
        p.z = fractalPair(src,i+4); p.previous = fractalPair(src,i+6);
        p.c = fractalPair(src,i+8); p.weight = fractalPair(src,i+10); p.pole = fractalPair(src,i+12);
        p.dz = fractalPair(src,i+14); p.dprevious = fractalPair(src,i+16); p.dc = fractalPair(src,i+18);
        p.threshold = asfloat(src[i+20]); p.tolerance = asfloat(src[i+21]);
        return p;
    }

    public FractalState fractalInit(FractalInput p)
    {
        FractalState s = {};
        s.z = p.z; s.previous = p.previous; s.dz = p.dz; s.dprevious = p.dprevious;
        s.id = p.id; s.channels = p.channels; s.basin = 0xffffffff;
        s.minimum = s.maximum = length(p.z-p.pole);
        if (!all(isfinite(float4(p.z,p.previous)))) s.status = 6;
        if (p.family>17 || !all(isfinite(float4(p.c,p.weight))) ||
            ((p.family==2 || p.family==3 || p.family==5) && p.degree<2)) s.status = 7;
        return s;
    }

    public float2 fractalMul(float2 a, float2 b)
    {
        return float2(a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x);
    }

    float2 quotient(float2 a, float2 b)
    {
        float m = max(abs(b.x),abs(b.y));
        float2 n = b/m;
        return fractalMul(a/m,float2(n.x,-n.y))/dot(n,n);
    }

    float2 integerPower(float2 x, uint n)
    {
        float2 value = float2(1,0);
        while (n!=0)
        {
            if ((n&1)!=0) value = fractalMul(value,x);
            n >>= 1;
            if (n!=0) x = fractalMul(x,x);
        }
        return value;
    }

    public void fractalStep(FractalInput p, inout FractalState s)
    {
        if (s.status!=0) return;
        uint m = p.family == 13 ? ((s.index & 1)==0 ? 1 : 7) : p.family;
        ++s.index;
        float2 one = float2(1,0);
        float2 z = s.z, dz = s.dz;
        if (m==4 || m==5) { z.y = -z.y; dz.y = -dz.y; }
        if (m==6)
        {
            if (any(z==0)) s.derivativeStatus=1;
            dz *= sign(z);
            z = abs(z);
        }
        float2 square = fractalMul(z,z), ds = 2*fractalMul(z,dz);
        float2 value = square+p.c, tangent = ds+p.dc;
        if (m==2 || m==3 || m==5)
        {
            value = integerPower(z,p.degree)+p.c;
            tangent = float(p.degree)*fractalMul(integerPower(z,p.degree-1),dz)+p.dc;
        }
        if (m==7)
        {
            value += fractalMul(p.weight,s.previous);
            tangent += fractalMul(p.weight,s.dprevious);
        }
        if (m==8 || m==9)
        {
            float2 b = m==8 ? z-p.pole : 2*z+p.c-2*one;
            if (all(b==0)) { s.status=4; return; }
            float2 q = quotient(m==8 ? p.weight : value-one,b);
            if (m==8)
            {
                value += q;
                tangent -= quotient(fractalMul(q,dz),b);
            }
            else
            {
                value = fractalMul(q,q);
                tangent = 2*fractalMul(q,quotient(tangent-fractalMul(q,2*dz+p.dc),b));
            }
        }
        if (m==10 || m==11)
        {
            float2 sn = float2(sin(z.x)*cosh(z.y),cos(z.x)*sinh(z.y));
            float2 cs = float2(cos(z.x)*cosh(z.y),-sin(z.x)*sinh(z.y));
            value = (m==10 ? sn : cs)+p.c;
            tangent = fractalMul(m==10 ? cs : -sn,dz)+p.dc;
        }
        if (m==12)
        {
            float2 e = exp(z.x)*float2(cos(z.y),sin(z.y));
            value = e+p.c;
            tangent = fractalMul(e,dz)+p.dc;
        }
        if (m==14 || m==16)
        {
            if (length(2*z)<=p.tolerance) { s.status=4; return; }
            float2 delta = quotient(square-one,2*z);
            float2 slope = .5*(one+quotient(one,square));
            float2 w = m==16 ? p.weight : one;
            value = z-fractalMul(w,delta)+(m==16 ? p.c : 0);
            tangent = dz-fractalMul(w,fractalMul(slope,dz))+(m==16 ? p.dc : 0);
        }
        if (m==15)
        {
            float2 b = 3*square+one;
            if (length(2*b)<=p.tolerance) { s.status=4; return; }
            value = quotient(fractalMul(z,square+3*one),b);
            float2 q = quotient(square-one,b);
            tangent = 3*fractalMul(fractalMul(q,q),dz);
        }
        if (m==17)
        {
            value = fractalMul(square,z)-3*z+p.c;
            tangent = 3*fractalMul(square-one,dz)+p.dc;
        }
        if (!all(isfinite(value))) { s.status=6; return; }
        if (!all(isfinite(tangent)) && s.derivativeStatus==0) s.derivativeStatus=3;
        s.previous = s.z; s.z = value;
        s.dprevious = s.dz; s.dz = s.derivativeStatus==0 ? tangent : 0;
        ++s.transitions;
        float trap = length(value-p.pole);
        s.minimum = min(s.minimum,trap);
        s.maximum = max(s.maximum,trap);
    }

    public void fractalStore(RWStructuredBuffer<uint> dst, uint i, FractalState s)
    {
        dst[i]=s.id; dst[i+1]=s.status; dst[i+2]=s.index; dst[i+3]=s.derivativeStatus;
        dst[i+4]=asuint(s.z.x); dst[i+5]=asuint(s.z.y);
        dst[i+6]=asuint(s.previous.x); dst[i+7]=asuint(s.previous.y);
        dst[i+8]=asuint(s.dz.x); dst[i+9]=asuint(s.dz.y);
        dst[i+10]=asuint(s.dprevious.x); dst[i+11]=asuint(s.dprevious.y);
        dst[i+12]=asuint(s.minimum); dst[i+13]=asuint(s.maximum);
        dst[i+14]=asuint(s.smoothIndex); dst[i+15]=asuint(s.potential);
        dst[i+16]=asuint(s.residual); dst[i+17]=asuint(s.ratio);
        dst[i+18]=s.basin; dst[i+19]=s.channels; dst[i+20]=s.transitions; dst[i+21]=1;
    }
}
