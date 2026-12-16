import almond.math.types;
import almond.math.linalg;
using namespace almond;
struct F {};
struct G {};
[shader("compute")]
[numthreads(1,1,1)]
void main()
{
    Quaternion q;
    Direction3<F> v;
    let invalid = rotate(q,v);
}
