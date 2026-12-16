import almond.math.types;
import almond.math.linalg;
import almond.math.transforms;
import almond.math.camera;
import almond.math.geometry;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
struct F {};
void store3(uint b,float3 v){put(b,v.x);put(b+1,v.y);put(b+2,v.z);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    float uv=get(i);
    uint b=80*i;
    let m=fromRows<F,F>(float4(-2,0,0,0),float4(0,1,0,0),float4(0,0,1,0));
    Normal3<F> n={float3(0,0,1)};
    Tangent3<F> tangent={float3(1,1,0)};
    let tbn=tangentFrame(m,n,tangent,uv);
    store3(b,tbn.value.t);store3(b+3,tbn.value.b);put(b+6,tbn.value.signUV);
    outputs[b+7]=uint(tbn.status);
    tangent.xyz=n.xyz;
    outputs[b+8]=uint(tangentFrame(m,n,tangent,uv).status);
    outputs[b+9]=uint(tangentFrame(m,n,tangent,0).status);
    ClipConvention conv={false,(i&1)!=0,(i&2)!=0};
    let projectionValue=projection(float4(-1,1,-1,1),float2(1,8),conv,true).value;
    FrustumPlanes f=extractPlanes(projectionValue.m,conv);
    for(int k=0;k<6;++k) f.planes[k]*=k+1.f;
    outputs[b+10]=uint(classify(f,float3(0,0,-2),0,float3(0)));
    outputs[b+11]=uint(classify(f,float3(3,0,-2),0,float3(0)));
    outputs[b+12]=uint(classify(f,float3(0,0,-.5f),.5f,float3(0)));
    Box touch={float3(-1,-1,-2),float3(1,1,-.5f),false};
    outputs[b+13]=uint(classify(f,touch));
    put(b+14,f.planes[4].w/f.planes[4].z);
    put(b+15,f.planes[5].w/f.planes[5].z);
    Box box={float3(-1),float3(1),false};
    let shear=fromRows<F,F>(float4(-2,1,0,3),float4(0,1,0,2),float4(0,0,1,1));
    let image=bounds(shear,box);
    store3(b+16,image.lo);store3(b+19,image.hi);
    let pc=closestPlane(float3(0,0,3),float4(0,0,2,-2));
    put(b+22,pc.value.parameter);put(b+23,pc.value.squared);put(b+24,pc.value.point.z);
    let q=closestSegment(float2(2,3),float2(1,1),float2(1,1));
    put(b+25,q.parameter);put(b+26,q.squared);
    outputs[b+27]=uint(closestBox(float3(0),emptyBox()).status);
    Box single={float3(1),float3(1),false};
    put(b+28,closestBox(float3(0),single).value.squared);
    outputs[b+29]=uint(contains(unite(emptyBox(),box),float3(0)));
    float3 d=float3(1,asfloat(i%2==0?0:0x80000000u),0);
    let interval=rayBox(float3(0,1,0),d,box);
    put(b+30,interval.t);put(b+31,interval.end);
    outputs[b+32]=uint(rayBox(float3(0,2,0),d,box).relation);
    float3 zero=float3(0),x=float3(1,0,0),y=float3(0,1,0),z=float3(0,0,1);
    float4 plane=float4(z,0);
    outputs[b+33]=uint(linePlane(z,d,plane,false).relation);
    outputs[b+34]=uint(linePlane(zero,d,plane,false).relation);
    outputs[b+35]=uint(linePlane(z,z,plane,true).relation);
    put(b+36,linePlane(z,z,plane,false).t);
    float3 o=float3(.25f,.25f,1);
    let hit=rayTriangle(o,-z,zero,x,y,Cull.none,true);
    put(b+37,hit.t);store3(b+38,hit.barycentric);
    outputs[b+41]=uint(rayTriangle(o,-z,zero,y,x,Cull.back,true).relation);
    outputs[b+42]=uint(rayTriangle(z,-z,zero,x,y,Cull.none,false).relation);
    outputs[b+43]=uint(rayTriangle(z,-z,zero,x,y,Cull.none,true).relation);
    outputs[b+44]=uint(rayTriangle(zero,x,zero,x,y,Cull.none,true).relation);
    float e=0x1p-23f;
    let maybe=rayTriangle(float3(1-e,1,1),-z,zero,float3(1,1+e,0),y,Cull.none,true);
    outputs[b+45]=uint(maybe.relation);
    Pick best=emptyPick();
    best=consider(best,hit,i%2==0?7:4,1);
    best=consider(best,hit,i%2==0?4:7,1);
    outputs[b+46]=best.id;
    best=consider(best,maybe,3,2);
    outputs[b+47]=uint(best.needsRefinement && !best.found);
    Viewport vp={float2(10,20),float2(800,600),true};
    let ray=screenRay(prepare(projectionValue).value,float2(410,320),vp).value;
    float3 local=ray.origin*float3(1,1,2)+float3(.25f,.25f,2);
    let heading=ray.direction*float3(1,1,2);
    let localHit=rayTriangle(local,tryNormalize(heading).value,zero,x,y,Cull.none,true);
    let chosen=consider(consider(emptyPick(),hit,8,.25f),localHit,42,norm(heading));
    outputs[b+48]=chosen.id;
    put(b+49,chosen.distance);
    store3(b+50,project(projectionValue,ray.origin+chosen.distance*ray.direction,vp).value);
    for(int j=53;j<80;++j) outputs[b+j]=0;

}
