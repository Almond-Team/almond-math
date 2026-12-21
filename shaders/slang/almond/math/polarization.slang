import almond.math.types;
namespace almond
{
    // Propagation frame, a cross b = d. Jones time dependence exp(-i omega t).
    public struct WaveFrame { public float3 a; public float3 b; public float3 d; }
    public struct Stokes { public WaveFrame frame; public float4 iquv; }
    public struct Mueller { public WaveFrame src; public WaveFrame dst; public float4x4 matrix; }

    public bool validWaveFrame(WaveFrame f)
    {
        return abs(dot(f.a,f.a)-1.f)<2.e-5f && abs(dot(f.b,f.b)-1.f)<2.e-5f &&
            abs(dot(f.d,f.d)-1.f)<2.e-5f && abs(dot(f.a,f.b))<2.e-5f &&
            all(abs(cross(f.a,f.b)-f.d)<2.e-5f);
    }

    public bool waveFrameMatches(WaveFrame f, WaveFrame g)
    {
        return all(abs(f.a-g.a)<2.e-5f) && all(abs(f.d-g.d)<2.e-5f);
    }

    public Checked<Stokes> applyMueller(Mueller op, Stokes x)
    {
        if(!validWaveFrame(x.frame)||!validWaveFrame(op.src)||!validWaveFrame(op.dst)||
            !waveFrameMatches(op.src,x.frame))return {x,Status.invalid};
        Stokes y={op.dst,mul(op.matrix,x.iquv)};
        return {y,all(isfinite(y.iquv))?Status.ok:Status.nonFinite};
    }

    public Checked<Mueller> composeMueller(Mueller after, Mueller before)
    {
        if(!validWaveFrame(before.dst)||!validWaveFrame(after.src)||!waveFrameMatches(before.dst,after.src))
            return {before,Status.invalid};
        Mueller result={before.src,after.dst,mul(after.matrix,before.matrix)};
        return {result,Status.ok};
    }

    public Checked<Mueller> waveFrameMap(WaveFrame f, WaveFrame g)
    {
        float c=dot(f.a,g.a),s=dot(f.b,g.a);
        float r=c*c-s*s,t=2.f*c*s;
        Mueller op={f,g,float4x4(1,0,0,0, 0,r,t,0, 0,-t,r,0, 0,0,0,1)};
        return {op,validWaveFrame(f)&&validWaveFrame(g)&&all(abs(f.d-g.d)<2.e-5f)?Status.ok:Status.invalid};
    }

    public Checked<Mueller> reframeMueller(Mueller op, WaveFrame src, WaveFrame dst)
    {
        let a=waveFrameMap(src,op.src);
        let b=waveFrameMap(op.dst,dst);
        if(a.status!=Status.ok||b.status!=Status.ok)return {op,Status.invalid};
        Mueller result={src,dst,mul(b.value.matrix,mul(op.matrix,a.value.matrix))};
        return {result,Status.ok};
    }

    public Mueller linearPolarizer(WaveFrame f)
    {
        return {f,f,float4x4(.5,.5,0,0, .5,.5,0,0, 0,0,0,0, 0,0,0,0)};
    }

    public Checked<Mueller> retarder(WaveFrame f, float delta)
    {
        float c=cos(delta),s=sin(delta);
        Mueller op={f,f,float4x4(1,0,0,0, 0,1,0,0, 0,0,c,-s, 0,0,s,c)};
        return {op,!isfinite(delta)?Status.nonFinite:validWaveFrame(f)?Status.ok:Status.invalid};
    }
}
