import almond.math.fractal_algebra;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint phase; };
[[vk::push_constant]] Params params;
Hyper readState(uint i)
{
    Hyper z;
    for(uint k=0;k<4;++k){z.lo[k]=asfloat(outputs[i+k]);z.hi[k]=asfloat(outputs[i+k+4]);}
    return z;
}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=inputs[0])return;
    uint i=4+tid.x*48,o=tid.x*24;
    uint kind=inputs[i+1],id=inputs[i+2],order=inputs[i+3],width=inputs[i+6];
    uint first=inputs[i+4],limit=inputs[i+5];
    uint status=0,index=0,dstatus=0;
    Hyper z=hyperLoad(inputs,i+8),c=hyperLoad(inputs,i+16),dz=hyperLoad(inputs,i+24);
    Hyper a=hyperLoad(inputs,i+32),b=hyperLoad(inputs,i+40);
    if(inputs[i]!=1||kind>8||order>4||width!=(kind<3?2:kind<6?4:8)||first>limit||inputs[i+7]!=0||
       !hyperFinite(a)||!hyperFinite(b)||!hyperFinite(c))status=7;
    if(params.phase==2)
    {
        if(outputs[o]!=1||outputs[o+1]!=kind||outputs[o+2]!=id||outputs[o+6]!=width||outputs[o+7]!=order)
            status=7;
        if(status==0)
        {
            index=outputs[o+3];status=outputs[o+4];dstatus=outputs[o+5];
            if(status==0&&index!=first)status=7;
            z=readState(o+8);dz=readState(o+16);
        }
    }
    if(params.phase==1)limit=first;
    while(status==0)
    {
        if(!hyperFinite(z)){status=6;break;}
        if(!hyperFinite(dz)){dstatus=3;dz=(Hyper)0;}
        if(order==0&&hyperEscape(kind,z,c)){status=2;break;}
        if(index==limit)break;
        hyperStep(kind,order,a,b,c,z,dz);
        ++index;
    }
    outputs[o]=1;outputs[o+1]=kind;outputs[o+2]=id;outputs[o+3]=index;
    outputs[o+4]=status;outputs[o+5]=dstatus;outputs[o+6]=width;outputs[o+7]=order;
    for(uint j=0;j<4;++j)
    {
        outputs[o+8+j]=asuint(z.lo[j]);outputs[o+12+j]=asuint(z.hi[j]);
        outputs[o+16+j]=asuint(dz.lo[j]);outputs[o+20+j]=asuint(dz.hi[j]);
    }
}
