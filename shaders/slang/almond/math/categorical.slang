import almond.math.types;

namespace almond
{
    // Four consecutive words per CPU bin. The caller binds the table and supplies its offset in words.
    public Checked<uint> categoricalCdf(StructuredBuffer<uint> table, uint start, uint count, uint word)
    {
        uint size, stride;
        table.GetDimensions(size,stride);
        if (count==0) return {0,Status.zeroLength};
        if (start>size || count>(size-start)/4) return {0,Status.outOfRange};
        uint lo=0, hi=count;
        while (lo<hi)
        {
            uint mid=lo+(hi-lo)/2;
            uint base=start+4*mid;
            if ((table[base+3]&1)!=0 || word<table[base]) hi=mid;
            else lo=mid+1;
        }
        if (lo==count) return {0,Status.invalid};
        return {lo,Status.ok};
    }

    public Checked<uint> categoricalAlias(StructuredBuffer<uint> table, uint start, uint count, uint column, uint coin)
    {
        uint size, stride;
        table.GetDimensions(size,stride);
        if (count==0) return {0,Status.zeroLength};
        if (column>=count || start>size || count>(size-start)/4) return {0,Status.outOfRange};
        uint base=start+4*column;
        uint choice=(table[base+3]&2)!=0 || coin<table[base+1] ? column : table[base+2];
        if (choice>=count) return {0,Status.invalid};
        return {choice,Status.ok};
    }
}
