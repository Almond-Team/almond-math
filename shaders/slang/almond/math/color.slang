import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;

namespace almond
{
    public struct LinearRgb { public float3 rgb; }
    public struct Srgb { public float3 rgb; }
    public struct HdrRgb { public float3 rgb; }
    public struct Oklab { public float3 lab; }
    public enum Gamut { reject, clamp }
    public enum Tone { reinhard, acesFitted }

    public Checked<LinearRgb> boundedColor(HdrRgb v,Gamut policy)
    {
        if(!finite(maxAbs(v.rgb))) return {{float3(0)},Status.nonFinite};
        if(policy==Gamut.reject && (any(v.rgb<0) || any(v.rgb>1))) return {{float3(0)},Status.outOfRange};
        return {{saturate(v.rgb)},Status.ok};
    }
    public Checked<Srgb> toSrgb(LinearRgb v)
    {
        let checked=boundedColor({v.rgb},Gamut.reject);
        if(checked.status!=Status.ok) return {{float3(0)},checked.status};
        float3 r;
        for(int i=0;i<3;++i){
            float x=v.rgb[i];
            r[i]=x<=.0031308f ? 12.92f*x : min(1.f,1.055f*pow(x,1.f/2.4f)-.055f);
        }
        return {{r},Status.ok};
    }
    public Checked<LinearRgb> toLinear(Srgb v)
    {
        let checked=boundedColor({v.rgb},Gamut.reject);
        if(checked.status!=Status.ok) return checked;
        float3 r;
        for(int i=0;i<3;++i){
            float x=v.rgb[i];
            r[i]=x<=.04045f ? x/12.92f : min(1.f,pow((x+.055f)/1.055f,2.4f));
        }
        return {{r},Status.ok};
    }
    public Checked<Oklab> toOklab(HdrRgb v)
    {
        if(!finite(maxAbs(v.rgb))) return {{float3(0)},Status.nonFinite};
        float3 a=mul(float3x3(.4122214708,.5363325363,.0514459929,
                              .2119034982,.6806995451,.1073969566,
                              .0883024619,.2817188376,.6299787005),v.rgb);
        float3 r=mul(float3x3(.2104542553,.7936177850,-.0040720468,
                              1.9779984951,-2.4285922050,.4505937099,
                              .0259040371,.7827717662,-.8086757660),
                     float3(cubeRoot(a.x),cubeRoot(a.y),cubeRoot(a.z)));
        return {{r},finite(maxAbs(r))?Status.ok:Status.outOfRange};
    }
    public Checked<HdrRgb> fromOklab(Oklab v)
    {
        if(!finite(maxAbs(v.lab))) return {{float3(0)},Status.nonFinite};
        float3 a=mul(float3x3(1,.3963377774,.2158037573,
                              1,-.1055613458,-.0638541728,
                              1,-.0894841775,-1.2914855480),v.lab);
        float3 r=mul(float3x3(4.0767416621,-3.3077115913,.2309699292,
                              -1.2684380046,2.6097574011,-.3413193965,
                              -.0041960863,-.7034186147,1.7076147010),a*a*a);
        return {{r},finite(maxAbs(r))?Status.ok:Status.outOfRange};
    }
    public Checked<HdrRgb> expose(HdrRgb v,float ev)
    {
        if(!finite(maxAbs(v.rgb)) || !finite(ev)) return {v,Status.nonFinite};
        if(any(v.rgb<0)) return {v,Status.invalid};
        float3 r=v.rgb*exp2(ev);
        return {{r},finite(maxAbs(r))?Status.ok:Status.outOfRange};
    }
    public Checked<LinearRgb> toneMap(HdrRgb v,float ev,Tone method)
    {
        let exposed=expose(v,ev);
        if(exposed.status!=Status.ok) return {{float3(0)},exposed.status};
        float3 x=exposed.value.rgb;
        if(method==Tone.reinhard) return {{x/(1.f+x)},Status.ok};
        float3 a=mul(float3x3(.59719,.35458,.04823,.076,.90834,.01566,.0284,.13383,.83777),x);
        float3 b=(a*(a+.0245786f)-.000090537f)/(a*(.983729f*a+.432951f)+.238081f);
        float3 color=mul(float3x3(1.60475,-.53108,-.07367,-.10208,1.10813,-.00605,-.00327,-.07276,1.07602),b);
        if(!finite(maxAbs(color))) return {{float3(0)},Status.outOfRange};
        return {{saturate(color)},Status.ok};
    }
}
