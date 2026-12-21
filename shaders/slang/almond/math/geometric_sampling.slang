import almond.math.types;
import almond.math.probability;

namespace almond
{
    public struct SurfaceDraw
    {
        public float3 position;
        public float3 weights;
        public uint face;
        public AreaDensity density;
    }

    public struct AngularDraw
    {
        public float3 direction;
        public SolidAngleDensity density;
    }

    static const float twoPi = 6.283185307179586f;

    // Evaluate sin(2*pi*t) after reduction to [-pi/2,pi/2].
    float sinTurn(float t)
    {
        float a=t-floor(t);
        float x=twoPi*(0.25f-abs(0.25f-abs(a-0.5f)));
        float z=x*x;
        float p=-1.f/39916800.f;
        p=1.f/362880.f+z*p;
        p=-1.f/5040.f+z*p;
        p=1.f/120.f+z*p;
        p=-1.f/6.f+z*p;
        return (a<0.5f?x:-x)*(1.f+z*p);
    }
    float2 polarSample(float r,float v)
    {
        return r*float2(sinTurn(v+0.25f),sinTurn(v));
    }

    bool unitSquare(float2 uv)
    {
        return all(uv>=0.f)&&all(uv<1.f);
    }
    SurfaceDraw invalidSurface()
    {
        return {float3(0),float3(0),0xffffffffu,{0.f,WeightStatus.invalid}};
    }
    AngularDraw invalidDirection()
    {
        return {float3(0),{0.f,WeightStatus.invalid}};
    }

    public SurfaceDraw diskSample(float radius,float2 uv)
    {
        float pdf=2.f/twoPi/radius/radius;
        if(!unitSquare(uv)||!(radius>0.f)||!(pdf>0.f)||!isfinite(pdf)) return invalidSurface();
        return {float3(polarSample(radius*sqrt(uv.x),uv.y),0.f),float3(0),0xffffffffu,{pdf,WeightStatus.inside}};
    }

    public AngularDraw coneSample(float cosMin,float2 uv)
    {
        if(!unitSquare(uv)||!(cosMin>=-1.f&&cosMin<1.f)) return invalidDirection();
        float h=(1.f-cosMin)*uv.x;
        return {float3(polarSample(sqrt(h*(2.f-h)),uv.y),1.f-h),{1.f/(twoPi*(1.f-cosMin)),WeightStatus.inside}};
    }
    public AngularDraw sphereSample(float2 uv) { return coneSample(-1.f,uv); }
    public AngularDraw hemisphereSample(float2 uv) { return coneSample(0.f,uv); }
    public AngularDraw cosineHemisphereSample(float2 uv)
    {
        if(!unitSquare(uv)) return invalidDirection();
        float z=sqrt(1.f-uv.x);
        return {float3(polarSample(sqrt(uv.x),uv.y),z),{2.f*z/twoPi,WeightStatus.inside}};
    }
    public SurfaceDraw triangleSample(float3 a,float3 b,float3 c,float2 uv)
    {
        if(!unitSquare(uv)) return invalidSurface();
        float pdf=2.f/length(cross(b-a,c-a));
        if(!isfinite(pdf)||!(pdf>0.f))return invalidSurface();
        float s=sqrt(uv.x);
        float3 w=float3(1.f-s,s*(1.f-uv.y),s*uv.y);
        float3 p=w.x*a+w.y*b+w.z*c;
        if(!all(isfinite(p)))return invalidSurface();
        return {p,w,0xffffffffu,{pdf,WeightStatus.inside}};
    }

    // Packed CPU mesh table. Offset and stride are in uint words.
    public SurfaceDraw surfaceSample(StructuredBuffer<uint> table,uint start,uint count,float choice,float2 uv)
    {
        uint size,stride;
        table.GetDimensions(size,stride);
        if(start>size||count>(size-start)/12||!(choice>=0.f&&choice<1.f))return invalidSurface();
        uint lo=0,hi=count;
        while(lo<hi)
        {
            uint mid=lo+(hi-lo)/2;
            if(choice<asfloat(table[start+12*mid]))hi=mid;
            else lo=mid+1;
        }
        if(lo==count)return invalidSurface();
        uint i=start+12*lo;
        float pdf=asfloat(table[i+2]);
        if(!isfinite(pdf)||!(pdf>0.f))return invalidSurface();
        float3 a=asfloat(uint3(table[i+3],table[i+4],table[i+5]));
        float3 b=asfloat(uint3(table[i+6],table[i+7],table[i+8]));
        float3 c=asfloat(uint3(table[i+9],table[i+10],table[i+11]));
        SurfaceDraw hit=triangleSample(a,b,c,uv);
        if(hit.density.status!=WeightStatus.inside)return hit;
        hit.face=table[i+1];
        hit.density.value=pdf;
        return hit;
    }
}
