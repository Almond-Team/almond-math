import almond.math.types;
import almond.math.linalg;
import almond.math.ga.ega3;
import almond.math.ga.pga3;
import almond.math.ga.cga3;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
void store3(uint b,float3 v){put(b,v.x);put(b+1,v.y);put(b+2,v.z);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint b=96*i;
    float3 x=float3(1,0,0), y=float3(0,1,0), z=float3(0,0,1), zero=float3(0);
    float h=.7071067811865475f;
    Quaternion qz={float4(h,0,0,h)},qx={float4(h,h,0,0)};
    ega3::Vector3 a={x},v={y},w={z};
    let plane=ega3::wedge(a,v);
    let xy=ega3::product(a,v);
    let yx=ega3::product(v,a);
    put(b,ega3::product(w,w).s12_13_23.x);
    put(b+1,pga3::metric(float4(1,0,0,0),float4(1,0,0,0)));
    cga3::Expanded minus={zero,0,1};
    put(b+2,cga3::metric(minus,minus));
    put(b+3,xy.s12_13_23.y);put(b+4,yx.s12_13_23.y);
    let rz=ega3::fromQuaternion(qz,false).value;
    let rx=ega3::fromQuaternion(qx,false).value;
    store3(b+5,ega3::apply(ega3::compose(rx,rz),a).xyz);
    store3(b+8,ega3::apply(ega3::compose(rz,rx),a).xyz);
    store3(b+11,ega3::apply(ega3::reverse(rz),v).xyz);
    put(b+14,rz.even.s12_13_23.y);
    outputs[b+15]=uint(ega3::incident(a,plane).value && !ega3::incident(w,plane).value);
    outputs[b+16]=uint(ega3::incident(a,{zero}).status);
    let motor=pga3::motor(qz,float3(2,3,4)).value;
    let next=pga3::motor(qx,zero).value;
    pga3::Point p={2.f*x,2}, ideal={x,0}, origin={zero,1};
    let moved=pga3::apply(motor,p);
    store3(b+17,moved.numerator/moved.weight);
    store3(b+20,pga3::apply(motor,ideal).numerator);
    store3(b+23,pga3::apply(pga3::compose(next,motor),p).numerator*.5f);
    let identity=pga3::product(motor,pga3::reverse(motor));
    put(b+26,identity.real.x);put(b+27,norm(identity.dual));
    float2x4 coeff=pga3::coefficients(motor);
    for(int k=0;k<8;++k) put(b+28+k,coeff[k/4][k%4]);
    pga3::Plane floorPlane={z,0}, parallel={z,-1};
    let axis=pga3::join(origin,p);
    let joined=pga3::join({y,1},axis);
    outputs[b+36]=uint(pga3::kind(pga3::meet(floorPlane,parallel)));
    outputs[b+37]=uint(pga3::kind(pga3::meet(floorPlane,floorPlane)));
    outputs[b+38]=uint(pga3::pick(z,z,floorPlane).status);
    put(b+39,pga3::pick(z,-z,floorPlane).value);
    let face=pga3::apply(motor,joined);
    put(b+40,dot(face.normal,moved.numerator)+face.offset*moved.weight);
    let line=pga3::apply(motor,axis);
    put(b+41,norm(cross(moved.numerator,line.direction)-line.moment*moved.weight));
    cga3::Point point={float3(1,2,2)}, center={zero};
    let up=cga3::up(point).value;
    put(b+42,up.plus);put(b+43,up.minus);
    store3(b+44,cga3::down({2*up.xyz,2*up.plus,2*up.minus}).value.xyz);
    put(b+47,-2*cga3::metric(up,cga3::up(center).value));
    outputs[b+48]=uint(cga3::up({float3(10000,0,0)}).status);
    outputs[b+49]=uint(cga3::down({zero,1,1}).status);
    outputs[b+50]=uint(cga3::down({zero,0,0}).status);
    cga3::Sphere sphere={center,2};
    let roots=cga3::intersect(sphere,center,x).value;
    put(b+51,roots.parameters.x);put(b+52,roots.parameters.y);
    outputs[b+53]=cga3::intersect(sphere,{2*y},x).value.count;
    outputs[b+54]=cga3::intersect(sphere,{3*y},x).value.count;
    outputs[b+55]=uint(cga3::incident(sphere,{2*z},0));
    let circle=cga3::circle({x},{y},{-x});
    store3(b+56,cga3::tangent(circle.value,{x},1e-5f).value);
    outputs[b+59]=uint(cga3::circle({x},{zero},{-x}).status);
    let sim=cga3::similarity(qz,float3(2,3,4),2).value;
    let after=cga3::similarity(qx,zero,.5f).value;
    store3(b+60,cga3::apply(cga3::compose(after,sim).value,point).xyz);
    store3(b+63,ega3::apply(ega3::fromQuaternion({-qz.wxyz},false).value,a).xyz);
    float3 input=float3(get(i),get(i+params.count),get(i+2*params.count));
    ega3::Vector3 e={input};
    pga3::Point pp={input,1};
    store3(b+66,ega3::apply(rz,e).xyz);
    store3(b+69,pga3::apply(motor,pp).numerator);
    store3(b+72,cga3::apply(sim,{input}).xyz);
    put(b+75,xy.s12_13_23.x);put(b+76,xy.s12_13_23.z);put(b+77,xy.s12_13_23.w);
    for(int k=78;k<96;++k) outputs[b+k]=0;

}
