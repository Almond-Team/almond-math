import almond.math.types;

namespace almond
{
    public bool finite(float x) { return (asuint(x) & 0x7fffffffu) < 0x7f800000u; }
    public bool isNan(float x) { return (asuint(x) & 0x7fffffffu) > 0x7f800000u; }
    public bool isInf(float x) { return (asuint(x) & 0x7fffffffu) == 0x7f800000u; }
    public bool isSubnormal(float x) { uint u = asuint(x) & 0x7fffffffu; return u != 0 && u < 0x800000u; }
    [Differentiable]
    public float square(float x) { return x * x; }
    public float selectBits(bool condition, float a, float b)
    {
        uint mask = condition ? 0xffffffffu : 0;
        return asfloat((asuint(a) & mask) | (asuint(b) & ~mask));
    }
    public float minimum(float x, float y)
    {
        if (isNan(x)) return x;
        if (isNan(y)) return y;
        if (((asuint(x) | asuint(y)) & 0x7fffffffu) == 0) return asfloat(asuint(x) | asuint(y));
        return x < y ? x : y;
    }
    public float maximum(float x, float y) { return -minimum(-x, -y); }
    public float roundAway(float x)
    {
        float a = abs(x);
        float b = floor(a);
        return asfloat(asuint(b + (a - b >= 0.5f ? 1.f : 0.f)) | (asuint(x) & 0x80000000u));
    }
    public float roundEven(float x)
    {
        float a = abs(x);
        float b = floor(a);
        bool odd = b < 16777216.f && (uint(b) & 1u) != 0;
        bool up = a - b > 0.5f || (a - b == 0.5f && odd);
        return asfloat(asuint(b + (up ? 1.f : 0.f)) | (asuint(x) & 0x80000000u));
    }
    public float stepAt(float edge, float x)
    {
        if (isNan(edge) || isNan(x)) return asfloat(0x7fc00000u);
        return x < edge ? 0.f : 1.f;
    }
    public float bounded(float x, float lo, float hi) { return minimum(hi, maximum(lo,x)); }
    public float inverseLerp(float lo, float hi, float x) { return (x-lo)/(hi-lo); }
    public float remap(float lo, float hi, float a, float b, float x, bool limit)
    {
        float u = inverseLerp(lo,hi,x);
        return lerp(a,b,limit ? bounded(u,0.f,1.f) : u);
    }
    public Checked<float> checkedValue(float x)
    {
        if (!finite(x)) return {0.f, Status.outOfRange};
        return {x, Status.ok};
    }
    public Checked<float> tryDivide(float x, float y)
    {
        if (!finite(x) || !finite(y)) return {0.f, Status.nonFinite};
        if (y == 0.f) return {0.f, Status.zeroDivisor};
        return checkedValue(x/y);
    }
    public Checked<float> tryRemap(float lo,float hi,float a,float b,float x,bool limit)
    {
        if (!finite(x)||!finite(lo)||!finite(hi)||!finite(a)||!finite(b)) return {0.f,Status.nonFinite};
        if (lo == hi) return {0.f,Status.invalid};
        return checkedValue(remap(lo,hi,a,b,x,limit));
    }
    public float hypot2(float a, float b)
    {
        float m = maximum(abs(a),abs(b));
        if (m == 0 || !finite(m)) return m;
        return m*sqrt(square(a/m)+square(b/m));
    }
    public float powi(float x, int n)
    {
        uint k = n < 0 ? 0u-uint(n) : uint(n);
        float base = n < 0 ? 1.f/x : x;
        float result = 1.f;
        while (k != 0) {
            if ((k&1u)!=0) result *= base;
            base *= base;
            k >>= 1;
        }
        return result;
    }
    public float realPower(float x,float y)
    {
        if (y==0.f) return 1.f;
        if (x==0.f && y>0.f) return 0.f;
        if (x<0.f && trunc(y)==y && abs(y)<2147483648.f) return powi(x,int(y));
        return pow(x,y);
    }
    public float cubeRoot(float x) { return x==0.f ? x : sign(x)*pow(abs(x),1.f/3.f); }
    public float log1p(float x)
    {
        if (abs(x) < 0.0625f)
            return x*(1.f+x*(-0.5f+x*(1.f/3.f+x*(-0.25f+x*(0.2f+x*(-1.f/6.f+x/7.f))))));
        return log(1.f+x);
    }
    public float expm1(float x)
    {
        if (abs(x)<0.0625f) return x*(1.f+x*(0.5f+x*(1.f/6.f+x*(1.f/24.f+x*(1.f/120.f+x/720.f)))));
        return exp(x)-1.f;
    }
    public float2 sineCosine(float x) { float s,c; sincos(x,s,c); return float2(s,c); }
    public float separated(float a,float b,float c) { precise float product=a*b; precise float v=product+c; return v; }
    public float reciprocalRoot(float x, bool estimate=false)
    {
        uint u=asuint(x);
        if ((u&0x7fffffffu)==0) return asfloat(u|0x7f800000u);
        if (u==0x7f800000u) return 0.f;
        if (u>0x7f800000u) return asfloat(0x7fc00000u);
        // Reconstruct from the fraction in integer space, even with input FTZ.
        if (u<0x800000u) return 0x1p74f/sqrt(float(u)*0.5f);
        if (!estimate) return 1.f/sqrt(x);
        float y=asfloat(0x5f3759dfu-(u>>1));
        precise float product=(x*y)*y;
        return y*(1.5f-0.5f*product);
    }

    // One scalar dispatch specialized by a constant operation at call sites.
    public enum Op {
        neg, add, sub, scale, divide, product, squared, reciprocal, absolute, signum,
        down, up, truncate, nearest, even, fraction, modulo, remainder, mulAdd, separate,
        low, high, clampTo, unit, stepEdge, smooth, blend, inverseBlend,
        sine, cosine, tangent, arcsine, arccosine, arctangent, polar, degreesOf, radiansOf,
        root, cube, norm, power, integerPower, exponential, binaryExp, deltaExp,
        naturalLog, binaryLog, decimalLog, deltaLog, inverseRoot, estimateRoot
    }
    public float evaluate(Op op,float x,float y=0.f,float z=0.f)
    {
        switch(op) {
        case Op.neg:return -x;
        case Op.add:return x+y;
        case Op.sub:return x-y;
        case Op.scale:case Op.product:return x*y;
        case Op.divide:return x/y;
        case Op.squared:return square(x);
        case Op.reciprocal:return 1.f/x;
        case Op.absolute:return abs(x);
        case Op.signum:return sign(x);
        case Op.down:return floor(x);
        case Op.up:return ceil(x);
        case Op.truncate:return trunc(x);
        case Op.nearest:return roundAway(x);
        case Op.even:return roundEven(x);
        case Op.fraction:return frac(x);
        case Op.modulo:return x-y*floor(x/y);
        case Op.remainder:return fmod(x,y);
        case Op.mulAdd:return mad(x,y,z);
        case Op.separate:return separated(x,y,z);
        case Op.low:return minimum(x,y);
        case Op.high:return maximum(x,y);
        case Op.clampTo:return bounded(x,y,z);
        case Op.unit:return bounded(x,0.f,1.f);
        case Op.stepEdge:return stepAt(x,y);
        case Op.smooth:return smoothstep(x,y,z);
        case Op.blend:return lerp(x,y,z);
        case Op.inverseBlend:return inverseLerp(x,y,z);
        case Op.sine:return sin(x);
        case Op.cosine:return cos(x);
        case Op.tangent:
            // Reduce against a split pi/2 near the first pair of poles.
            if (abs(x)>1.5f && abs(x)<1.64f) {
                precise float d=(abs(x)-1.5707963705062866f)-(-4.371138828673793e-8f);
                return -sign(x)*(1.f/d-d*(1.f/3.f+d*d/45.f));
            }
            return tan(x);
        case Op.arcsine:return asin(x);
        case Op.arccosine:return acos(x);
        case Op.arctangent:return atan(x);
        case Op.polar:return atan2(x,y);
        case Op.degreesOf:return degrees(x);
        case Op.radiansOf:return radians(x);
        case Op.root:return sqrt(x);
        case Op.cube:return cubeRoot(x);
        case Op.norm:return hypot2(x,y);
        case Op.power:return realPower(x,y);
        case Op.integerPower:return powi(x,int(y));
        case Op.exponential:return exp(x);
        case Op.binaryExp:return exp2(x);
        case Op.deltaExp:return expm1(x);
        case Op.naturalLog:return log(x);
        case Op.binaryLog:return log2(x);
        case Op.decimalLog:return log10(x);
        case Op.deltaLog:return log1p(x);
        case Op.inverseRoot:return reciprocalRoot(x);
        default:return reciprocalRoot(x,true);
        }
    }
    public Checked<float> tryEvaluate(Op op,float x,float y=0.f,float z=0.f)
    {
        if (!finite(x)||!finite(y)||!finite(z)) return {0.f,Status.nonFinite};
        if ((op==Op.divide || op==Op.modulo || op==Op.remainder) && y==0.f) return {0.f,Status.zeroDivisor};
        if ((op==Op.reciprocal || op==Op.inverseRoot || op==Op.estimateRoot) && x==0.f) return {0.f,Status.zeroDivisor};
        if (((op==Op.root || op==Op.inverseRoot || op==Op.estimateRoot) && x<0.f) ||
            ((op==Op.naturalLog || op==Op.binaryLog || op==Op.decimalLog) && x<=0.f) ||
            (op==Op.deltaLog && x<=-1.f) || (op==Op.power && x<0 && trunc(y)!=y) ||
            ((op==Op.arcsine || op==Op.arccosine) && abs(x)>1.f) ||
            (op==Op.smooth && x>=y) || (op==Op.clampTo && y>z) ||
            (op==Op.inverseBlend && x==y) || (op==Op.integerPower && (trunc(y)!=y || abs(y)>=2147483648.f)))
            return {0.f,Status.invalid};
        return checkedValue(evaluate(op,x,y,z));
    }
}
