import almond.math.gs.projection;
import almond.math.gs.appearance;
using namespace almond::math::gs;

// This is a client shader: the application owns order, tiling and transparency.
struct Splat
{
    float4 centerDepthAlpha;
    float4 qAndRed;
    float2 greenBlue;
    uint id, padding;
}
[[vk::binding(0,0)]] StructuredBuffer<Splat> splats;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> order;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> bins;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> image;
struct Params
{
    uint width,height,count,capacity;
    uint stage,sequence,stride,rowGroups;
    uint tileColumns,wordsPerTile,chunkSize;
    float threshold;
}
[[vk::push_constant]] Params params;
static const uint empty=0xffffffff;
static const uint tile=16;

bool before(uint a,uint b)
{
    if(a==empty || b==empty) return a<b;
    Splat x=splats[a],y=splats[b];
    if(x.centerDepthAlpha.z!=y.centerDepthAlpha.z) return x.centerDepthAlpha.z<y.centerDepthAlpha.z;
    if(x.id!=y.id) return x.id<y.id;
    return a<b;
}

// Coarse bitsets index *sorted* positions. A set bit represents a contiguous
// chunk. Larger chunks reduce scratch memory without changing image quality.
void bin(uint i)
{
    if(i>=params.count) return;
    uint key=order[i];
    if(key==empty) return;
    Splat s=splats[key];
    float4 p=s.centerDepthAlpha;
    float2 radius=halfExtent(conic(s.qAndRed.xyz),p.w,params.threshold);
    float2 size=float2(params.width,params.height);
    if(any(p.xy+radius<.5f) || any(p.xy-radius>size-.5f)) return;
    uint2 lo=uint2(max(0.f,p.xy-radius-.5f))/tile;
    uint2 hi=uint2(min(size-1.f,p.xy+radius-.5f))/tile;
    if(any(lo>hi)) return;
    uint bit=i/params.chunkSize;
    InterlockedAdd(bins[0],1);
    for(uint y=lo.y;y<=hi.y;y++)
        for(uint x=lo.x;x<=hi.x;x++)
        {
            uint at=1+(y*params.tileColumns+x)*params.wordsPerTile+bit/32;
            InterlockedOr(bins[at],1u<<(bit%32));
        }
}
void raster(uint i)
{
    if(i>=params.width*params.height) return;
    uint2 pixel=uint2(i%params.width,i/params.width);
    uint start=1+(pixel.y/tile*params.tileColumns+pixel.x/tile)*params.wordsPerTile;
    float4 acc=float4(0,0,0,1);
    for(uint j=0;j<params.wordsPerTile;++j)
    {
        uint flags=bins[start+j];
        while(flags!=0)
        {
            uint first=params.chunkSize*(32*j+firstbitlow(flags));
            flags&=flags-1;
            for(uint k=first;k<min(first+params.chunkSize,params.count);++k)
            {
                uint key=order[k];
                if(key==empty) continue;
                Splat s=splats[key];
                float2 d=float2(pixel)+.5f-s.centerDepthAlpha.xy;
                float a=s.centerDepthAlpha.w*weight(s.qAndRed.xyz,d);
                if(a>=params.threshold)
                    acc=composeOrdered(acc,layer(float3(s.qAndRed.w,s.greenBlue),a));
            }
        }
    }
    image[i]=float4(acc.xyz,1.f-acc.w);
}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 group:SV_GroupID,uint3 lane:SV_GroupThreadID)
{
    uint i=(group.y*params.rowGroups+group.x)*64+lane.x;
    if(params.stage==0)
    {
        if(i>=params.capacity) return;
        uint key=empty;
        if(i<params.count)
        {
            float4 p=splats[i].centerDepthAlpha;
            if(p.z>0 && p.w>=params.threshold) key=i;
        }
        order[i]=key;
    }
    else if(params.stage==1)
    {
        if(i>=params.capacity/2) return;
        uint a=2*i-(i&(params.stride-1));
        uint b=a+params.stride;
        uint x=order[a],y=order[b];
        if(before(y,x)==((a&params.sequence)==0)) { order[a]=y;order[b]=x; }
    }
    else if(params.stage==2) bin(i);
    else raster(i);
}
