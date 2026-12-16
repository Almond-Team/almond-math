import almond.math.numeric;

[shader("vertex")]
float4 vertexMain(float4 v : POSITION) : SV_Position
{
    return float4(v.xy, almond::square(v.z), v.w);
}

[shader("fragment")]
float4 fragmentMain(float4 p : SV_Position) : SV_Target
{
    return float4(almond::square(p.x), p.yzw);
}
