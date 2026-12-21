import almond.math.geometric_sampling;
import almond.math.probability;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;

void storeSurface(uint i,SurfaceDraw hit)
{
    outputs[i]=uint(hit.density.status);
    outputs[i+1]=2u; // area
    outputs[i+2]=asuint(hit.density.value);
    outputs[i+3]=hit.face;
    for(uint j=0;j<3;j++)
    {
        outputs[i+4+j]=asuint(hit.position[j]);
        outputs[i+7+j]=asuint(hit.weights[j]);
    }
}
void storeAngular(uint i,AngularDraw hit)
{
    outputs[i]=uint(hit.density.status);
    outputs[i+1]=4u; // solid angle
    outputs[i+2]=asuint(hit.density.value);
    outputs[i+3]=0xffffffffu;
    for(uint j=0;j<3;j++)
    {
        outputs[i+4+j]=asuint(hit.direction[j]);
        outputs[i+7+j]=0;
    }
}

[shader("compute")]
[numthreads(BLOCK_SIZE,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    if(tid.x>=params.count)return;
    uint i=tid.x*4,j=tid.x*10;
    uint op=inputs[i];
    float2 uv=asfloat(uint2(inputs[i+1],inputs[i+2]));
    float parameter=asfloat(inputs[i+3]);
    if(op==0)storeSurface(j,diskSample(parameter,uv));
    else if(op==1)storeAngular(j,sphereSample(uv));
    else if(op==2)storeAngular(j,coneSample(parameter,uv));
    else if(op==3)storeAngular(j,hemisphereSample(uv));
    else if(op==4)storeAngular(j,cosineHemisphereSample(uv));
    else if(op==5)storeSurface(j,triangleSample(float3(0),float3(2,0,0),float3(0,1,0),uv));
    else storeSurface(j,surfaceSample(inputs,params.count*4,op==6?2:3,parameter,uv));
}
