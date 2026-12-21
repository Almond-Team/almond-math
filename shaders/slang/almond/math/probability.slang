namespace almond
{
    // Same status values as probability::WeightStatus in measure.hpp.
    public enum WeightStatus : uint
    {
        inside, outside, singular, invalid, incompatible, overflow
    }

    public struct AreaDensity { public float value; public WeightStatus status; }
    public struct SolidAngleDensity { public float value; public WeightStatus status; }

    public SolidAngleDensity areaToSolidAngle(AreaDensity area, float distance, float cosine)
    {
        if (area.status != WeightStatus.inside) return {0.f, area.status};
        if (!isfinite(area.value) || area.value < 0.f || !isfinite(distance) || distance < 0.f ||
            !isfinite(cosine) || abs(cosine) > 1.f)
            return {0.f, WeightStatus.invalid};
        if (distance == 0.f || cosine == 0.f) return {0.f, WeightStatus.singular};
        float jacobian = abs(cosine) / distance / distance;
        if (!isfinite(jacobian)) return {0.f, WeightStatus.invalid};
        if (jacobian == 0.f) return {0.f, WeightStatus.overflow};
        float result = area.value / jacobian;
        if (!isfinite(result)) return {0.f, WeightStatus.overflow};
        return {result, WeightStatus.inside};
    }
}
