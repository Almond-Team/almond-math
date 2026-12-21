namespace almond
{
    // Nodes and weights on [-1,1] are supplied by the caller.
    public struct GaussRule<let N:int>
    {
        public float nodes[N];
        public float weights[N];
        public float argument(int i,float a,float b){return lerp(a,b,(1+nodes[i])*0.5f);}
        public float integral(float samples[N],float a,float b)
        {
            float sum=0;
            for(int i=0;i<N;++i)sum+=weights[i]*samples[i];
            return sum*((b-a)*0.5f);
        }
    }
}
