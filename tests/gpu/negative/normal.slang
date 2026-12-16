import almond.math.types;
import almond.math.transforms;
using namespace almond;
struct F {};
struct G {};
[shader("compute")]
[numthreads(1,1,1)]
void main()
{
    NormalMatrix<F,G> m;
    Point3<F> p;
    let invalid = transform(m,p);
}
