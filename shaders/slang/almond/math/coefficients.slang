import almond.math.numeric;
import almond.math.types;

namespace almond
{
    // Shape and semantic space are part of the type. Axes are traversed last-fastest.
    // 0D = 1x1x1 with a scalar tag. Storage can have larger capacity for padding.
    public struct Coefficients<S, let X:int,let Y:int,let Z:int,let Capacity:int>
    {
        public float values[Capacity];
        public uint3 strides;
        public uint offset(uint i)
        {
            uint3 p = uint3(i/(Y*Z),(i/Z)%Y,i%Z);
            return p.x*strides.x+p.y*strides.y+p.z*strides.z;
        }
    }
    public struct Mapped<T>
    {
        public T value;
        public Status status;
        public uint index;
    }

    public Mapped<Coefficients<S,X,Y,Z,N>> map<S,let X:int,let Y:int,let Z:int,let N:int>(
        Op op,Coefficients<S,X,Y,Z,N> a,Coefficients<S,X,Y,Z,N> b,Coefficients<S,X,Y,Z,N> c)
    {
        Mapped<Coefficients<S,X,Y,Z,N>> result;
        result.value=a;
        result.status=Status.ok;
        result.index=0xffffffffu;
        for (uint i=0;i<X*Y*Z;++i) {
            uint p=a.offset(i), q=b.offset(i), r=c.offset(i);
            if (max(p,max(q,r))>=N) return {a,Status.invalid,i};
            let v=tryEvaluate(op,a.values[p],b.values[q],c.values[r]);
            if (v.status!=Status.ok) return {a,v.status,i};
            result.value.values[p]=v.value;
        }
        return result;
    }

    public Mapped<vector<float,N>> map<let N:int>(Op op,vector<float,N> a,vector<float,N> b,vector<float,N> c)
    {
        vector<float,N> result=a;
        for (uint i=0;i<N;++i) {
            let v=tryEvaluate(op,a[i],b[i],c[i]);
            if (v.status!=Status.ok) return {a,v.status,i};
            result[i]=v.value;
        }
        return {result,Status.ok,0xffffffffu};
    }
    public Mapped<matrix<float,R,C>> map<let R:int,let C:int>(
        Op op,matrix<float,R,C> a,matrix<float,R,C> b,matrix<float,R,C> c)
    {
        matrix<float,R,C> result=a;
        for(uint i=0;i<R;++i) for(uint j=0;j<C;++j){
            let v=tryEvaluate(op,a[i][j],b[i][j],c[i][j]);
            if (v.status!=Status.ok) return {a,v.status,i*C+j};
            result[i][j]=v.value;
        }
        return {result,Status.ok,0xffffffffu};
    }

    public enum Predicate { equal, different, less, greater, atMost, atLeast, truth, normal, nanValue, infinite, finiteValue, subnormal }
    public bool matches(Predicate p,float x,float y=0.f)
    {
        switch(p) {
        case Predicate.equal:return x==y;
        case Predicate.different:return x!=y;
        case Predicate.less:return x<y;
        case Predicate.greater:return x>y;
        case Predicate.atMost:return x<=y;
        case Predicate.atLeast:return x>=y;
        case Predicate.truth:return (asuint(x)&0x7fffffffu)!=0;
        case Predicate.normal:return finite(x) && (asuint(x)&0x7fffffffu)>=0x800000u;
        case Predicate.nanValue:return isNan(x);
        case Predicate.infinite:return isInf(x);
        case Predicate.finiteValue:return finite(x);
        default:return isSubnormal(x);
        }
    }
    public struct Reduction
    {
        public uint count, countTrue, firstOf, lastOf, argmin, argmax;
        public float sum, product, low, high;
        public bool anyOf(){return countTrue!=0;}
        public bool allOf(){return countTrue==count;}
        public bool noneOf(){return countTrue==0;}
        [mutating] public void push(float x,bool match)
        {
            if (match) {
                if (countTrue==0) firstOf=count;
                lastOf=count;
                ++countTrue;
            }
            if (count==0 || x<low || (isNan(x) && !isNan(low))) argmin=count;
            if (count==0 || x>high || (isNan(x) && !isNan(high))) argmax=count;
            low=count==0 ? x : minimum(low,x);
            high=count==0 ? x : maximum(high,x);
            sum+=x;
            product*=x;
            ++count;
        }
    }
    public Reduction emptyReduction()
    {
        return {0,0,0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu,0.f,1.f,0.f,0.f};
    }
    public Reduction reduce<S,let X:int,let Y:int,let Z:int,let N:int>(Coefficients<S,X,Y,Z,N> a,Predicate p,float y)
    {
        Reduction result=emptyReduction();
        for(uint i=0;i<X*Y*Z;++i){
            float x=a.values[a.offset(i)];
            result.push(x,matches(p,x,y));
        }
        return result;
    }
}
