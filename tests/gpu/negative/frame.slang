import almond.math.types;
import almond.math.linalg;
using namespace almond;
struct F {};
struct G {};
[shader("compute")]
[numthreads(1,1,1)]
void main()
{
    Linear<F,G,3,3> a;
    Vector<G,3> v;
    let invalid = apply(a,v);
}
