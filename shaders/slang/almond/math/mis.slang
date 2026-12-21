import almond.math.types;

namespace almond
{
    // One event, one measure. For an atom supply masses including zeros for continuous proposals.
    public struct MisEvent<let N:int>
    {
        public float density[N];

        public Checked<float> weight(uint selected, float allocation[N], bool oneSample, bool power)
        {
            if(selected>=N)return {0.f,Status.outOfRange};
            float total=0.f;
            float peak=0.f;
            for(int i=0;i<N;++i)
            {
                float a=allocation[i];
                if(!isfinite(a)||a<0.f||(!oneSample && floor(a)!=a))return {0.f,Status.invalid};
                if(a==0.f)continue;
                if(!isfinite(density[i])||density[i]<0.f)return {0.f,Status.invalid};
                total+=a;
                peak=max(peak,density[i]);
            }
            if(oneSample&&abs(total-1.f)>4.f*N*1.1920929e-7f)return {0.f,Status.invalid};
            if(peak==0.f)return {0.f,Status.zeroWeight};
            float largest=0.f;
            for(int j=0;j<N;++j)
                if(allocation[j]>0.f)largest=max(largest,allocation[j]*(density[j]/peak));
            if(!(largest>0.f))return {0.f,Status.outOfRange};
            float sum=0.f,numerator=0.f;
            for(int k=0;k<N;++k)
            {
                if(allocation[k]==0.f)continue;
                float r=(allocation[k]*(density[k]/peak))/largest;
                float term=power?r*r:r;
                if(k==selected)numerator=term;
                sum+=term;
            }
            return {numerator/sum,Status.ok};
        }
    }
}
