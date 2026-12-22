import almond.math.types;
import almond.math.philox;
import almond.math.categorical;
import almond.math.fractal_flame;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint phase; };
[[vk::push_constant]] Params params;
groupshared uint localBins[1280];

void deposit(uint cell,uint k,uint value,bool local)
{
    if(!value)return;
    uint old;
    if(local)InterlockedAdd(localBins[cell*5+k],value,old);
    else InterlockedAdd(outputs[inputs[10]+cell*inputs[11]+k],value,old);
    if(old>0xffffffffu-value)InterlockedOr(outputs[0],1u);
}
void accumulate(uint cell,float color,float opacity,bool local)
{
    uint mass=uint(round(saturate(opacity)*256));
    uint upper=uint(round(saturate(color*2-1)*mass));
    uint lower=uint(round(saturate(1-color*2)*mass));
    deposit(cell,0,1,local);deposit(cell,1,mass,local);
    deposit(cell,2,lower,local);deposit(cell,3,mass-lower-upper,local);deposit(cell,4,upper,local);
}
void advance(uint lane,bool local)
{
    uint src=inputs[6]+lane*12, dst=8+lane*16;
    uint id=inputs[src],previous=inputs[src+1],step=inputs[src+2];
    float4 point=flameRead4(inputs,src+4);
    float color=asfloat(inputs[src+8]),opacity=asfloat(inputs[src+9]);
    uint status=0,accepted=0,outside=0,rejected=0;
    uint count=inputs[2],limit=inputs[14];
    uint2 key=uint2(inputs[12],inputs[13]);
    if(params.phase==2)
    {
        if(outputs[dst]!=id||outputs[dst+3]!=1){InterlockedOr(outputs[0],2u);return;}
        previous=outputs[dst+1];step=outputs[dst+2];
        for(uint k=0;k<4;++k)point[k]=asfloat(outputs[dst+4+k]);
        color=asfloat(outputs[dst+8]);opacity=asfloat(outputs[dst+9]);
        status=outputs[dst+10];accepted=outputs[dst+11];outside=outputs[dst+12];rejected=outputs[dst+13];
        limit=inputs[15];
    }
    while(step<limit&&status==0)
    {
        uint2 address=uint2(id,step++);
        uint word=philoxWord(key,uint4(address,0,0));
        uint row=(previous==0xffffffffu||inputs[3]==1)?0:1+previous;
        Checked<uint> chosen=categoricalCdf(inputs,inputs[4]+row*count*4,count,word);
        if(chosen.status!=Status.ok){status=7;break;}
        uint base=inputs[5]+chosen.value*48;
        FlameResult value=flameApply(inputs,base,point,key,address,false);
        if(value.status!=0)
        {
            ++rejected;
            if(inputs[17]==0){status=value.status;break;}
            point=flameRead4(inputs,24);color=asfloat(inputs[28]);opacity=asfloat(inputs[29]);previous=0xffffffffu;
            continue;
        }
        point=value.point; previous=chosen.value;
        color=lerp(color,asfloat(inputs[base+42]),asfloat(inputs[base+43]));
        opacity=asfloat(inputs[base+44]);
        if(address.y<inputs[16])continue;
        float4 observation=point;
        float shade=color,alpha=opacity;
        if(inputs[18]!=0)
        {
            uint finalMap=inputs[18];
            FlameResult vis=flameApply(inputs,finalMap,point,key,address,true);
            if(vis.status!=0){++rejected;continue;}
            observation=vis.point;
            shade=lerp(shade,asfloat(inputs[finalMap+42]),asfloat(inputs[finalMap+43]));
            alpha*=asfloat(inputs[finalMap+44]);
        }
        float4 viewport=flameRead4(inputs,20);
        float2 p=(observation.xy-viewport.xy)*viewport.zw;
        if(!all(p>=0)||!all(p<float2(inputs[8],inputs[9]))){++outside;continue;}
        accumulate(uint(p.y)*inputs[8]+uint(p.x),shade,alpha,local);
        ++accepted;
    }
    outputs[dst]=id;outputs[dst+1]=previous;outputs[dst+2]=step;outputs[dst+3]=1;
    for(uint k=0;k<4;++k)outputs[dst+4+k]=asuint(point[k]);
    outputs[dst+8]=asuint(color);outputs[dst+9]=asuint(opacity);outputs[dst+10]=status;
    outputs[dst+11]=accepted;outputs[dst+12]=outside;outputs[dst+13]=rejected;
    outputs[dst+14]=0;outputs[dst+15]=0;
}
[shader("compute")]
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 64
#endif
[numthreads(BLOCK_SIZE,1,1)]
void main(uint3 tid:SV_DispatchThreadID, uint index:SV_GroupIndex)
{
    uint i=tid.x;
    if(inputs[0]!=1)return;
    if(params.phase==3)
    {
        if(i>=inputs[1])return;
        uint src=32+i*24,dst=i*6;
        FlameResult v=flameVary(flameVariation(inputs,src),flameRead4(inputs,src+12),
                          uint4(inputs[src+16],inputs[src+17],inputs[src+18],inputs[src+19]),inputs[src+20]);
        outputs[dst]=inputs[src+21];outputs[dst+1]=v.status;
        for(uint j=0;j<4;++j)outputs[dst+2+j]=asuint(v.point[j]);
        return;
    }
    uint cells=inputs[8]*inputs[9];
    if(params.phase==0)
    {
        if(i==0)outputs[0]=0;
        if(i<cells)for(uint k=0;k<5;++k)outputs[inputs[10]+i*inputs[11]+k]=(i==0&&k==0)?inputs[19]:0;
        return;
    }
    bool local=inputs[7]!=0;
    if(local)
    {
        for(uint j=index;j<cells*5;j+=BLOCK_SIZE)localBins[j]=0;
        GroupMemoryBarrierWithGroupSync();
    }
    if(i<inputs[1])advance(i,local);
    if(local)
    {
        GroupMemoryBarrierWithGroupSync();
        for(uint j=index;j<cells*5;j+=BLOCK_SIZE)deposit(j/5,j%5,localBins[j],false);
    }
}
