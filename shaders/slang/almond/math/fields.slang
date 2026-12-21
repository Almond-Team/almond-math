namespace almond
{
    // One record consists of revision, expected revision, mode and observation
    // counts, prior mean/variance, observation noise, then (basis,z) pairs and
    // (cross,alpha,whitened cross) triples. The caller bounds each record.
    public struct FieldResult { public float4 values; public uint status; }
    public FieldResult predictField(StructuredBuffer<uint> data, uint offset, uint words)
    {
        if(words<7 || data[offset]!=data[offset+1])return {float4(0),1};
        uint m=data[offset+2], n=data[offset+3];
        if(m>(words-7)/2 || n>(words-7-2*m)/3)return {float4(0),2};
        float sample=0, mean=asfloat(data[offset+4]), variance=asfloat(data[offset+5]);
        float noise=asfloat(data[offset+6]);
        if(!(variance>=0 && noise>=0))return {float4(0),3};
        float tol=64.f*1.1920929e-7f*float(n)*variance;
        uint p=offset+7;
        for(uint i=0;i<m;i++){sample+=asfloat(data[p])*asfloat(data[p+1]);p+=2;}
        for(uint j=0;j<n;j++)
        {
            mean+=asfloat(data[p])*asfloat(data[p+1]);
            float v=asfloat(data[p+2]); variance-=v*v;p+=3;
        }
        if(!(variance>=-tol))return {float4(0),3};
        variance=max(variance,0.f);
        float4 result=float4(sample,mean,variance,variance+noise);
        if(!all(isfinite(result)))return {float4(0),3};
        return {result,0};
    }
}
