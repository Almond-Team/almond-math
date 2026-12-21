import almond.math.types;

namespace almond
{
    // Edge values are finite and strictly increasing. Slot 0 and slot edgeCount are outside the grid.
    public Checked<uint> histogramSlot(StructuredBuffer<uint> edges, uint offset, uint edgeCount,
                                        float x, bool includeRight)
    {
        uint size, stride;
        edges.GetDimensions(size,stride);
        if (edgeCount<2 || offset>size || edgeCount>size-offset) return {0,Status.invalid};
        if (!isfinite(x)) return {0,Status.nonFinite};
        if (includeRight && x==asfloat(edges[offset+edgeCount-1])) return {edgeCount-1,Status.ok};
        uint lo=0, hi=edgeCount;
        while (lo<hi)
        {
            uint mid=lo+(hi-lo)/2;
            if (asfloat(edges[offset+mid])>x) hi=mid;
            else lo=mid+1;
        }
        return {lo,Status.ok};
    }

    public Checked<uint> mergeCounts(uint left, uint right)
    {
        if (right>0xffffffffu-left) return {0,Status.outOfRange};
        return {left+right,Status.ok};
    }

    public struct Moments1
    {
        public uint count;
        public float mean;
        public float central;
    }

    public Checked<Moments1> mergeMoments(Moments1 a, Moments1 b)
    {
        let n=mergeCounts(a.count,b.count);
        if (n.status!=Status.ok) return {a,n.status};
        if (!isfinite(a.mean) || !isfinite(b.mean) || !isfinite(a.central) || !isfinite(b.central))
            return {a,Status.nonFinite};
        if (a.central<0 || b.central<0) return {a,Status.invalid};
        if (a.count==0) return {b,Status.ok};
        if (b.count==0) return {a,Status.ok};
        float w=float(b.count)/float(n.value);
        float d=b.mean-a.mean;
        Moments1 result={n.value,a.mean+w*d,a.central+b.central+float(a.count)*w*d*d};
        if (!isfinite(result.mean) || !isfinite(result.central)) return {a,Status.outOfRange};
        return {result,Status.ok};
    }
}
