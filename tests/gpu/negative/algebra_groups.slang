import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.transforms;
import almond.math.algebra_groups;
using namespace almond;
struct A {};struct B {};
[shader("compute")]
[numthreads(1,1,1)]
void main(){
    Spin3<A,B> q;
    let invalid = compose(q,q);
}
