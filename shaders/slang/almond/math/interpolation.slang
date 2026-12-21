namespace almond
{
    public float linearSegment(float2 endpoints,float t){return lerp(endpoints.x,endpoints.y,t);}
    public float cubicSegment(float4 c,float t){return ((c.w*t+c.z)*t+c.y)*t+c.x;}
    public float bilinearCell(float4 v,float2 p)
    {
        return lerp(linearSegment(v.xy,p.x),linearSegment(v.zw,p.x),p.y);
    }
    public float trilinearCell(float4 lower,float4 upper,float3 p)
    {
        return lerp(bilinearCell(lower,p.xy),bilinearCell(upper,p.xy),p.z);
    }
}
