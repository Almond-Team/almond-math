import almond.math.gaussian;
import almond.math.algebra_groups;
import almond.math.algebra_types;
import almond.math.pose;

namespace almond::math::gs
{
    [Differentiable]
    public float3 atTime(float3 x,float3 velocity,float3 quadratic,float3 cubic,float t)
    {
        return x+t*(velocity+t*(quadratic+t*cubic));
    }
    [Differentiable]
    public float visibility(float dt,float logDuration)
    {
        float z=dt*exp(-logDuration);
        return exp(-.5f*z*z);
    }
    [Differentiable]
    public float3 bezierWeights(float dt,float logDuration)
    {
        float x=clamp(.5f+.25f*dt*exp(-logDuration),0.f,1.f);
        return float3((1-x)*(1-x),2*x*(1-x),x*x);
    }
    [Differentiable]
    public float3 refineDiagonal(float3 diagonal,float3 residual,no_diff bool logDomain)
    {
        return logDomain?diagonal*exp(residual):diagonal+residual;
    }
    // Both Hamilton operands are unit quaternions in wxyz, components of the
    // external vector are mapped to quaternion components in declared order.
    public float4x4 spinFactor(Spin4Pair pair,float4 scales)
    {
        return transpose(float4x4(spin4Action(pair,float4(scales.x,0,0,0)),
                                  spin4Action(pair,float4(0,scales.y,0,0)),
                                  spin4Action(pair,float4(0,0,scales.z,0)),
                                  spin4Action(pair,float4(0,0,0,scales.w))));
    }
    [Differentiable]
    public float3 movePivot(float3 center,float3 pivot,float3 omega,float3 velocity,float t)
    {
        float3 w=t*omega,v=t*velocity;
        float z=dot(w,w),c,a,b;
        if(z<.01f)
        {
            c=1.f-z/6.f+z*z/120.f;
            a=.5f-z/24.f+z*z/720.f;
            b=1.f/6.f-z/120.f+z*z/5040.f;
        }
        else
        {
            float theta=sqrt(z);
            c=sin(theta)/theta;
            a=(1.f-cos(theta))/z;
            b=(1.f-c)/z;
        }
        float3 r=cross(w,center-pivot);
        float3 u=cross(w,v);
        return center+c*r+a*cross(w,r)+v+a*u+b*cross(w,u);
    }
}
