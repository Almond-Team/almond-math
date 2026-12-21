import almond.math.types;
import almond.math.coefficients;
import almond.math.polynomial;
import almond.math.interpolation;
import almond.math.quadrature;
using namespace almond;
[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint count; };
[[vk::push_constant]] Params params;
float get(uint i){return asfloat(inputs[i]);}
void put(uint i,float value){outputs[i]=asuint(value);}
struct Space {};
[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=params.count)return;
    uint j=1+i*14, k=i*20;
    float x=get(j), t=get(j+1);
    LocalApproximation<3,2> a;
    a.mode=MultiplyAdd.separate;
    for(int r=0;r<3;++r)a.p.c[r]=get(j+2+r);
    a.q.c[0]=get(j+5); a.q.c[1]=get(j+6);
    float2 pair=a.p.valueDerivative(x,a.mode);
    put(k,pair.x); put(k+1,pair.y);
    put(k+2,a.p.estrin(x,a.mode));
    put(k+3,a.p.clenshaw(t,a.mode));
    put(k+4,a.p.casteljau(t,a.mode));
    LocalApproximation<2,2> ratio;
    ratio.mode=a.mode;
    ratio.p.c[0]=1; ratio.p.c[1]=0.5f;
    ratio.q=a.q;
    let rational=ratio.evaluate(PolynomialOp.rational,x);
    put(k+5,rational.value); outputs[k+6]=uint(rational.status);
    put(k+7,a.q.horner(x,a.mode));
    Coefficients<Space,1,1,1,1> scalar;
    scalar.strides=uint3(1); scalar.values[0]=x;
    put(k+8,a.evaluate(PolynomialOp.horner,scalar).value.values[0]);
    float3 v=float3(x,t,x);
    put(k+9,a.evaluate(PolynomialOp.estrin,v).value.z);
    float2x3 matrixArg=float2x3(v,v);
    put(k+10,a.evaluate(PolynomialOp.derivative,matrixArg).value[1][2]);
    Coefficients<Space,2,2,2,10> block;
    block.strides=uint3(5,2,1);
    for(int h=0;h<10;++h)block.values[h]=h==8?t:0.f;
    put(k+11,a.evaluate(PolynomialOp.clenshaw,block).value.values[8]);
    put(k+12,a.p.horner(x,MultiplyAdd.fused));
    float4 coeff=float4(get(j+2),get(j+3),get(j+4),get(j+7));
    put(k+13,linearSegment(coeff.xy,t));
    put(k+14,cubicSegment(coeff,t));
    float4 cell=float4(0,1,2,3);
    put(k+15,bilinearCell(cell,float2(t,0.5f)));
    put(k+16,trilinearCell(cell,cell-1,float3(t,0.5f,0.5f)));
    GaussRule<2> rule;
    float samples[2];
    for(int h=0;h<2;++h){
        rule.nodes[h]=get(j+8+h); rule.weights[h]=get(j+10+h);
        float u=rule.argument(h,0,get(j+12));
        samples[h]=u*u*u;
    }
    put(k+17,rule.integral(samples,0,get(j+12)));
    put(k+18,a.evaluate(PolynomialOp.casteljau,v).value.y);
    outputs[k+19]=i;
}
