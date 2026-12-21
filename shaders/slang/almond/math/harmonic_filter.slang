import almond.math.harmonics;
import almond.math.types;

namespace almond
{
    public enum LambertResponse : uint { irradiance, unitAlbedo }

    public RealSH lambertSH(RealSH c, LambertResponse response)
    {
        float scale=response==LambertResponse.irradiance?3.141592653589793f:1.f;
        RealSH result;
        for(uint k=0;k<16;k++)
        {
            float factor=k==0?1.f:k<4?2.f/3.f:k<9?0.25f:0.f;
            result.values[k]=c.values[k]*(factor*scale);
        }
        return result;
    }

    public Checked<RealSH> accumulateSH(RealSH previous, RealSH basis, float sampleValue, float solidAngle)
    {
        if(!(solidAngle>=0.f)||!isfinite(solidAngle)||!isfinite(sampleValue))return {previous,Status.invalid};
        RealSH result;
        for(uint k=0;k<16;k++)
        {
            result.values[k]=previous.values[k]+basis.values[k]*solidAngle*sampleValue;
            if(!isfinite(result.values[k]))return {previous,Status.outOfRange};
        }
        return {result,Status.ok};
    }
}
