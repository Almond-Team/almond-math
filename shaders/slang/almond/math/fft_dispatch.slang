namespace almond
{
    public struct FFTParams
    {
        public uint op, count, length, stride;
        public uint previous, radix, base, groups;
        public uint x, y, z, flags;
        public uint sx, sy, sz, sb;
        public uint root, aux, padded, reserved;
        public uint gx, gy, scale, tolerance;
    }
    public uint fftGroup(FFTParams p,uint3 g) { return g.x+p.gx*(g.y+p.gy*g.z); }
    // Line index excludes the transformed axis.
    public uint fftAt(uint line,uint i,uint n,uint step)
    {
        return (line/step*n+i)*step+line%step;
    }
    public uint4 fftCoord(FFTParams p,uint i)
    {
        return uint4(i%p.x,i/p.x%p.y,i/(p.x*p.y)%p.z,i/(p.x*p.y*p.z));
    }
    public uint4 fftOpposite(FFTParams p,uint4 v)
    {
        uint3 dim=uint3(p.x,p.y,p.z);
        return uint4((dim-v.xyz)%dim,v.w);
    }
    public uint fftAddress(FFTParams p,uint4 v)
    {
        return v.x*p.sx+v.y*p.sy+v.z*p.sz+v.w*p.sb;
    }
}
