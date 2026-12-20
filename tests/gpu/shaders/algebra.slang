import almond.math.skinning;
import almond.math.numeric;
import almond.math.pose;
import almond.math.transforms;
import almond.math.algebra_groups;
import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_tensor;
import almond.math.algebra_types;
using namespace almond;
struct World {};
struct Camera {};
struct Screen {};
struct Sample
{
    Spin4Pair spins[2];
    RigidPair bones[4];
    Tensor234 tensor;
    Bivector3 area;
    Pose3 pose;
    PoseJacobian jac;
    float4 point;
    float4 weights;
    uint4 indices;
};
[[vk::binding(0,0)]] StructuredBuffer<Sample> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
void put(uint i,float value) { outputs[i] = asuint(value); }
void put3(uint i,float3 v) { for(int k=0;k<3;++k) put(i+k,v[k]); }
void put4(uint i,float4 v) { for(int k=0;k<4;++k) put(i+k,v[k]); }
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= params.count) return;
    let a = inputs[id.x];
    uint b = 160 * id.x;
    put4(b, a.spins[0].left);
    put4(b+4, a.spins[0].right);
    put4(b+8, a.bones[0].real);
    put4(b+12, a.bones[0].dual);
    put4(b+16, a.area.xy_xz_yz);
    put4(b+20, float4(a.jac.sideRowsColumnsStride));
    for(int k=0;k<12;++k) put(b+24+k,a.jac.rows[k]);
    put4(b+36,a.pose.wxyz);
    put4(b+40,a.pose.translation);
    put(b+44,float(tensorOffset(a.tensor,uint3(1,2,3))));
    put(b+45,float(tensorStatus(a.tensor)));
    put(b+46,a.tensor.values[35]);
    put(b+47,a.tensor.values[0]);
    for(uint k=0;k<4;++k) for(uint i=0;i<2;++i) for(uint j=0;j<3;++j)
        put(b+48+6*k+3*i+j,permute423(a.tensor,uint3(k,i,j)).value);
    for(uint i=0;i<2;++i) for(uint k=0;k<4;++k)
        put(b+72+4*i+k,contractMiddle(a.tensor,uint2(i,k),float3(1,-2,4)).value);
    Linear<World,Camera,3,3> m={float3x3(2,0,0,0,3,0,0,0,0)};
    Area3<World> area={a.area.xy_xz_yz.xyz};
    put3(b+80,exteriorSquare(m,area).xy_xz_yz);
    OrthonormalPlane<World> plane={float3(1,0,1),float3(1,0,0),float3(0,1,0)};
    Point3<World> p={a.point.xyz};
    put3(b+83,projectPlane(plane,p).xyz);
    put4(b+86,spin4Action(a.spins[0],a.point));
    put4(b+90,spin4Action(a.spins[1],a.point));
    Spin3<World,Camera> q={a.pose.wxyz};
    Spin3<Camera,Screen> r={a.spins[0].left};
    Direction3<World> d={p.xyz};
    let product=compose(r,q);
    put4(b+94, product.wxyz);
    put3(b+98, rotate(product,d).xyz);
    put3(b+101, rotate(compose(projectRotation(r),projectRotation(q)),d).xyz);
    Rigid<World,Camera> g={projectRotation(q),a.pose.translation.xyz};
    Rigid<Camera,Screen> h={projectRotation(r),float3(3,-1,2)};
    put3(b+104,transform(compose(h,g),p).xyz);
    put3(b+107,transform(compose(h,g),d).xyz);
    Similarity<World,Camera> sim={g,2.f};
    put3(b+110,transform(sim,p).value.xyz);
    Twist<World> local={float3(0,0.0625f,-0.125f),float3(0.25f,-0.125f,0.0625f)};
    if(id.x%7==6) local.omega=0;
    let globalStep=adjoint(g,local);
    float2 focal=float2(2,-4),center=float2(1,-2);
    let lc=transform(leftUpdate(g,globalStep),p);
    let rc=transform(rightUpdate(g,local),p);
    let ll=leftRows(transform(g,p),focal);
    let rr=rightRows(g,p,focal);
    put(b+113,float(ll.status));
    let err=residual(transform(g,p),focal,center);
    let lw=poseVjp(ll.value,err.value);
    let rw=poseVjp(rr.value,err.value);
    put3(b+114,lw.angular); put3(b+117,lw.linear);
    put3(b+120,rw.angular); put3(b+123,rw.linear);
    float2 jl=poseJvp(ll.value,globalStep),jr=poseJvp(rr.value,local);
    put(b+126,jl.x); put(b+127,jl.y); put(b+128,jr.x); put(b+129,jr.y);
    float2 el=residual(lc,focal,center).value,er=residual(rc,focal,center).value;
    put(b+130,el.x); put(b+131,el.y); put(b+132,er.x); put(b+133,er.y);
    put3(b+134,lc.xyz); put3(b+137,rc.xyz);
    put(b+140,dot(jl,err.value)); put(b+141,dot(rw.angular,local.omega)+dot(rw.linear,local.velocity));
    put(b+142,float(rr.status));
    let skin=dqs4(a.bones,a.indices,a.weights);
    put(b+143,float(skin.status));
    put(b+144,float(skin.value.pivot));
    put(b+145,float(skin.value.flips));
    put4(b+146,skin.value.pair.real);
    put4(b+150,skin.value.pair.dual);
    float3 pos=0,normal=0;
    if(skin.status==Status.ok)
    {
        pos=skinPoint<World,Camera>(skin.value.pair,p).xyz;
        Normal3<World> n={float3(1,0,0)};
        normal=skinNormal<World,Camera>(skin.value.pair,n).xyz;
    }
    put3(b+154,pos);
    put3(b+157,normal);
}
