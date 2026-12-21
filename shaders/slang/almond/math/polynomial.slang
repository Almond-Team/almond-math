import almond.math.types;
import almond.math.numeric;
import almond.math.coefficients;
namespace almond
{
    public enum MultiplyAdd { separate, fused }
    public enum PolynomialOp { horner, estrin, derivative, clenshaw, casteljau, rational }
    public float polynomialStep(float a, float x, float b, MultiplyAdd mode)
    {
        if (mode == MultiplyAdd.fused) return mad(a,x,b);
        precise float product = a*x;
        precise float result = product+b;
        return result;
    }

    // Positive capacity. Coefficients in ascending order, including the full constant term.
    public struct Polynomial<let N:int>
    {
        public float c[N];
        public float horner(float x, MultiplyAdd mode)
        {
            float y=c[N-1];
            for(int i=N-2;i>=0;--i) y=polynomialStep(y,x,c[i],mode);
            return y;
        }
        public float2 valueDerivative(float x, MultiplyAdd mode)
        {
            float y=c[N-1], d=0;
            for(int i=N-2;i>=0;--i){
                d=polynomialStep(d,x,y,mode);
                y=polynomialStep(y,x,c[i],mode);
            }
            return float2(y,d);
        }
        public float estrin(float x, MultiplyAdd mode)
        {
            float t[N]=c;
            for(int n=N;n>1;n=(n+1)/2){
                for(int i=0;i<n/2;++i) t[i]=polynomialStep(t[2*i+1],x,t[2*i],mode);
                if(n%2!=0)t[n/2]=t[n-1];
                x*=x;
            }
            return t[0];
        }
        public float clenshaw(float x, MultiplyAdd mode)
        {
            float a=0,b=0;
            for(int j=N-1;j>0;--j){
                float next=polynomialStep(a,2*x,c[j]-b,mode);
                b=a; a=next;
            }
            return polynomialStep(a,x,c[0]-b,mode);
        }
        public float casteljau(float x, MultiplyAdd mode)
        {
            float t[N]=c;
            for(int k=N-1;k>0;--k)
                for(int i=0;i<k;++i)t[i]=polynomialStep(x,t[i+1],(1-x)*t[i],mode);
            return t[0];
        }
    }

    public struct LocalApproximation<let N:int,let M:int>
    {
        public Polynomial<N> p;
        public Polynomial<M> q;
        public MultiplyAdd mode;
        public Checked<float> evaluate(PolynomialOp op, float x)
        {
            if(!finite(x))return {0.f,Status.nonFinite};
            float y;
            switch(op){
            case PolynomialOp.estrin:y=p.estrin(x,mode);break;
            case PolynomialOp.derivative:y=p.valueDerivative(x,mode).y;break;
            case PolynomialOp.clenshaw:y=p.clenshaw(x,mode);break;
            case PolynomialOp.casteljau:y=p.casteljau(x,mode);break;
            case PolynomialOp.rational:
                float den=q.horner(x,mode);
                if(!finite(den))return {0.f,Status.nonFinite};
                if(den==0)return {0.f,Status.zeroDivisor};
                y=p.horner(x,mode)/den;break;
            default:y=p.horner(x,mode);break;
            }
            return {y,finite(y)?Status.ok:Status.nonFinite};
        }
        public Mapped<vector<float,K>> evaluate<let K:int>(PolynomialOp op, vector<float,K> x)
        {
            vector<float,K> y=x;
            for(uint i=0;i<K;++i){
                let r=evaluate(op,x[i]);
                if(r.status!=Status.ok)return {x,r.status,i};
                y[i]=r.value;
            }
            return {y,Status.ok,0xffffffffu};
        }
        public Mapped<matrix<float,R,C>> evaluate<let R:int,let C:int>(PolynomialOp op, matrix<float,R,C> x)
        {
            matrix<float,R,C> y=x;
            for(uint i=0;i<R;++i)for(uint j=0;j<C;++j){
                let r=evaluate(op,x[i][j]);
                if(r.status!=Status.ok)return {x,r.status,i*C+j};
                y[i][j]=r.value;
            }
            return {y,Status.ok,0xffffffffu};
        }
        public Mapped<Coefficients<S,X,Y,Z,K>> evaluate<S,let X:int,let Y:int,let Z:int,let K:int>(
            PolynomialOp op, Coefficients<S,X,Y,Z,K> x)
        {
            var y=x;
            for(uint i=0;i<X*Y*Z;++i){
                uint k=x.offset(i);
                if(k>=K)return {x,Status.invalid,i};
                let r=evaluate(op,x.values[k]);
                if(r.status!=Status.ok)return {x,r.status,i};
                y.values[k]=r.value;
            }
            return {y,Status.ok,0xffffffffu};
        }
    }
}
