import almond.math.types;
import almond.math.linalg;
import almond.math.transforms;
import almond.math.camera;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
struct Object {};
struct World {};
struct Camera {};
void store3(uint b,float3 v){put(b,v.x);put(b+1,v.y);put(b+2,v.z);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint flags=inputs[i], b=48*i;
    ClipConvention c={(flags&1)!=0,(flags&2)!=0,(flags&4)!=0};
    Viewport vp={float2(10,20),float2(800,600),(flags&8)!=0};
    bool integerCenters=(flags&16)!=0, ortho=(flags&32)!=0;
    float signZ=c.leftHanded?1.f:-1.f;
    float2 range=float2(1,10);
    Projection p=intrinsics(float2(400,300),float2(310,220),vp,integerCenters,range,c).value;
    if(ortho) p=projection(float4(-2,2,-1,1),range,c,false).value;
    let r=prepare(p);
    let center=project(p,float3(0,0,4*signZ),vp);
    store3(b,center.value);
    put(b+3,project(p,float3(0,0,signZ),vp).value.z);
    put(b+4,project(p,float3(0,0,10*signZ),vp).value.z);
    put(b+5,viewZ(p,center.value.z).value);
    put(b+6,linearDepth(p,center.value.z).value);
    store3(b+7,unproject(r.value,center.value,vp).value);
    float2 xy=float2(311.5f+(flags>>6),263.5f);
    let ray=screenRay(r.value,xy,vp);
    store3(b+10,ray.value.origin);
    store3(b+13,ray.value.direction);
    store3(b+16,project(p,ray.value.origin+3.f*ray.value.direction,vp).value);
    outputs[b+19]=uint(ray.status);
    outputs[b+20]=uint(divideWeight(float4(1,2,3,0)).status);
    Viewport empty={float2(0),float2(0),false};
    outputs[b+21]=uint(project(p,float3(0,0,1),empty).status);
    Projection broken={(float4x4)0,c,true};
    outputs[b+22]=uint(prepare(broken).status);
    outputs[b+23]=uint(unproject(r.value,float3(asfloat(0x7f800000u)),vp).status);
    let model=fromRows<Object,World>(float4(2,0,0,1),float4(0,3,0,-2),float4(0,0,4,-6));
    Point3<Object> local={float3(1,1,.5f)};
    Normal3<Object> normal={float3(1,1,0)};
    let world=transform(model,local);
    let view=lookAt<World,Camera>({float3(1,0,2)},{float3(1,0,1)},{float3(0,1,0)},false).value;
    let pos=transform(view,world);
    let camera=projection(float4(-1,2,-1,1),range,{false,false,false},true).value;
    vp.down=true;
    store3(b+24,world.xyz);
    store3(b+27,transform(normalMatrix(model).value,normal).xyz);
    float4 clip=toClip(camera,pos.xyz);
    store3(b+30,clip.xyz);put(b+33,clip.w);
    let screen=project(camera,pos.xyz,vp);
    store3(b+34,screen.value);
    float3 recovered=unproject(camera,screen.value,vp).value;
    float3 w=mul(transpose(view.linear.m),recovered-view.translation);
    store3(b+37,mul(inverse(model.linear).value.m,w-model.translation));
    for(int j=40;j<48;++j) outputs[b+j]=0;

}
