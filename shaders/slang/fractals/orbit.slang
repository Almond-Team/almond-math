import almond.math.fractal_complex;
import almond.math.fractal_orbits;
using namespace almond;

[[vk::binding(0,0)]] StructuredBuffer<uint> inputs;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> outputs;
struct Params { uint phase; };
[[vk::push_constant]] Params params;

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x, count=inputs[1], active=inputs[5], density=inputs[6];
    if (inputs[0]!=1 || inputs[4]!=32) return;
    if (params.phase==0)
    {
        if (i<=count) outputs[active+i]=0;
        if (i<=inputs[7]) outputs[density+i]=0;
        return;
    }
    if (i>=count) return;
    if (params.phase==2)
    {
        if (i>=outputs[active]) return;
        i=outputs[active+1+i];
        if (i>=count) return;
    }
    FractalInput p=fractalInput(inputs,16+32*i);
    FractalState s;
    if (params.phase==1) s=fractalInit(p);
    else s=fractalRestore(outputs,32*i);
    if (params.phase==3)
    {
        fractalReplay(inputs,outputs,p,s);
        return;
    }
    bool start=params.phase==1;
    fractalAdvance(p,start ? inputs[2] : inputs[3],start,s);
    fractalStore(outputs,32*i,s);
    if (start && s.status==0 && s.index<inputs[3])
    {
        uint slot;
        InterlockedAdd(outputs[active],1,slot);
        outputs[active+1+slot]=i;
    }
}
