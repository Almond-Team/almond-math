import almond.math.types;
import almond.math.numeric;
import almond.math.linalg;

using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i) {return asfloat(inputs[i]);}
void put(uint i,float x) {outputs[i]=asuint(x);}
struct F {};
struct G {};
void store3(uint b,float3 v){put(b,v.x);put(b+1,v.y);put(b+2,v.z);}
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if (i>=params.count) return;

    float x=get(i),h=0.7071067811865475f;
    uint b=i*64;
    let u=tryNormalize(float3(3.f*x,4.f*x,0));
    outputs[b]=uint(u.status);
    store3(b+1,u.value);
    put(b+4,norm(float2(3.f*x,4.f*x)));
    Linear<F,F,2,2> shift={float2x2(1,1,0,1)}, stretch={float2x2(2,0,0,1)};
    Vector<F,2> v={float2(1,1)};
    put(b+5,apply(compose(stretch,shift),v).v.x);
    put(b+6,apply(compose(shift,stretch),v).v.x);
    Linear<F,G,2,3> a={float2x3(1,2,-1,-2,0,3)};
    Linear<F,F,3,3> sigma={float3x3(4,1,0,1,3,1,0,1,2)};
    let cov=covariance(a,sigma);
    for(int j=0;j<4;++j) put(b+7+j,cov.m[j/2][j%2]);
    sigma.m=float3x3(1,0,0,0,0,0,0,0,0);
    put(b+11,determinant(covariance(a,sigma).m));
    put(b+12,transposed(componentProduct(a,a)).m[1][0]);
    float t=i==0?0.f:i==1?.25f:i==2?.5f:i==3?-1.f:0.f;
    Linear<F,G,2,2> diag={float2x2(1,0,0,.25f)};
    outputs[b+13]=uint(inverse(diag,t).status);
    diag.m[0][0]=x;
    outputs[b+14]=uint(inverse(diag).status);
    diag.m[0]=diag.m[1];
    outputs[b+15]=uint(inverse(diag).status);
    Linear<F,G,3,3> small={float3x3(1e-6f,0,0,0,1e-6f,0,0,0,1e-6f)};
    Vector<G,3> rhs={float3(1e-6f,2e-6f,3e-6f)};
    let solution=solve(small,rhs);
    store3(b+16,solution.value.v);
    outputs[b+19]=uint(solution.status);
    Linear<F,G,4,4> m={float4x4(0,2,0,1,1,0,0,0,0,0,3,1,0,0,0,1)};
    let inv=inverse(m);
    let left=mul(inv.value.m,m.m);
    let right=mul(m.m,inv.value.m);
    float residual=0;
    for(int j=0;j<4;++j) for(int k=0;k<4;++k) {
        float e=j==k?1.f:0.f;
        residual=max(residual,max(abs(left[j][k]-e),abs(right[j][k]-e)));
    }
    put(b+20,detOf(m));put(b+21,residual);
    outputs[b+22]=uint(inv.status);
    Vector<G,4> target={float4(5,1,10,1)};
    put(b+23,solve(m,target).value.v.z);
    Direction3<F> axis={float3(1,0,0)};
    Rotation<F,F> start={float4(1,0,0,0)};
    Rotation<F,F> end={float4(0,0,0,i%2==0?1.f:-1.f)};
    store3(b+24,rotate(slerp(start,end,.5f).value,axis).xyz);
    store3(b+27,rotate(nlerp(start,end,.5f).value,axis).xyz);
    let rz=rotation<F,F>({float4(h,0,0,h)},true).value;
    let rx=rotation<F,F>({float4(h,h,0,0)},true).value;
    store3(b+30,rotate(compose(rx,rz),axis).xyz);
    store3(b+33,rotate(compose(rz,rx),axis).xyz);
    store3(b+36,rotate(reverseRotation(rz),rotate(rz,axis)).xyz);
    store3(b+39,rotate(fromMatrix(rotationMatrix(end)).value,axis).xyz);
    outputs[b+42]=uint(rotation<F,F>({2.f*end.wxyz},false).status);
    outputs[b+43]=uint(rotation<F,F>({float4(0)},true).status);
    Linear<F,F,3,3> reflection={float3x3(-1,0,0,0,1,0,0,0,1)};
    outputs[b+44]=uint(fromMatrix(reflection).status);
    store3(b+45,rotate(rotation<F,F>({2.f*end.wxyz},true).value,axis).xyz);
    put(b+48,toAxisAngle(axisAngle<F>({float3(0,0,1)},1.f).value).w);
    Linear<F,G,2,3> rect={float2x3(1,2,3,4,5,6)};
    Vector<F,3> arg={float3(7,8,9)};
    put(b+49,apply(rect,arg).v.x);put(b+50,apply(rect,arg).v.y);
    Linear<F,G,2,2> pair={float2x2(1,2,3,4)};
    Vector<G,2> pairRhs={float2(5,11)};
    put(b+51,solve(pair,pairRhs).value.v.y);
    put(b+52,detOf(pair));
    put(b+53,detOf(small));
    for(int j=54;j<64;++j) outputs[b+j]=0;

}
