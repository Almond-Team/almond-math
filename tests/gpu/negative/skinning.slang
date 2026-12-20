import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.transforms;
import almond.math.numeric;
import almond.math.skinning;
using namespace almond;
struct A {};struct B {};
[shader("compute")]
[numthreads(1,1,1)]
void main(){
    Spin4Pair p;
    Normal3<A> n;
    let invalid = skinNormal<A,B>(p,n);
}
