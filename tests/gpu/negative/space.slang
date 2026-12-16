import almond.math.numeric;
import almond.math.coefficients;
using namespace almond;
struct World {};
struct View {};
[shader("compute")]
[numthreads(1,1,1)]
void main()
{
    Coefficients<World,2,3,4,24> a;
    Coefficients<View,2,3,4,24> b;
    let invalid = map(Op.add,a,b,a);
}
