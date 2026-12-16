import almond.math.types;
import almond.math.linalg;
import almond.math.transforms;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
struct F {};
struct G {};
float4 row(uint a){return float4(get(a),get(a+1),get(a+2),get(a+3));}
void store3(uint b,float3 v){put(b,v.x);put(b+1,v.y);put(b+2,v.z);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    uint a=i*12,b=i*40;
    let m=fromRows<F,G>(row(a),row(a+4),row(a+8));
    Point3<F> p={float3(1)};
    Direction3<F> d={float3(1)};
    Normal3<F> n={float3(1)};
    store3(b,transform(m,p).xyz);
    store3(b+3,transform(m,d).xyz);
    let nm=normalMatrix(m);
    outputs[b+6]=uint(nm.status);
    store3(b+7,transform(nm.value,n).xyz);
    float h=.7071067811865475f;
    Rigid<F,F> r={{float4(h,0,0,h)},float3(0)};
    TRS<F,F> trs={r,float3(2,1,1)};
    TSR<F,F> tsr={r,trs.factors};
    Direction3<F> axis={float3(1,0,0)};
    store3(b+10,transform(affine(trs),axis).xyz);
    store3(b+13,transform(affine(tsr),axis).xyz);
    outputs[b+16]=uint(decompose(affine(trs)).status);
    outputs[b+17]=uint(decompose(m).status);
    Rigid<F,F> identity={{float4(1,0,0,0)},float3(0)};
    TRS<F,F> left={identity,float3(1)};
    TRS<F,F> right={{{float4(0,0,0,i==0?1.f:-1.f)},float3(4,0,0)},float3(3,1,1)};
    Point3<F> point={float3(1,0,0)};
    for(int k=0;k<3;++k) store3(b+18+3*k,transform(affine(interpolate(left,right,k*.5f,true).value),point).xyz);
    Affine<F,F> maps[4];
    for(int j=0;j<4;++j) maps[j]=affine(identity);
    maps[1].translation.x=4;
    let blend=lbs4(maps,float4(1,3,0,0));
    put(b+27,transform(blend.value,point).xyz.x);
    put(b+28,transform(blend.value,axis).xyz.x);
    outputs[b+29]=uint(lbs4(maps,float4(0)).status);
    outputs[b+30]=uint(lbs4(maps,float4(-1,1,1,1)).status);
    outputs[b+31]=uint(lbs4(maps,float4(asfloat(0x7f800000u),1,1,1)).status);
    maps[1]=affine(identity);
    maps[1].linear.m[0][0]=-1;
    maps[1].linear.m[1][1]=-1;
    let flat=lbs4(maps,float4(1,1,0,0));
    outputs[b+32]=uint(normalMatrix(flat.value).status);
    put(b+33,transform(flat.value,point).xyz.x);
    Similarity<F,F> sim={r,2.f};
    put(b+34,transform(affinity(sim).value,axis).xyz.y);
    put(b+35,dot(transform(nm.value,n).xyz,transform(m,d).xyz));
    for(int j=36;j<40;++j) outputs[b+j]=0;

}
