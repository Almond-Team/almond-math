import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.algebra_tensor;
using namespace almond;
struct A {};struct B {};
[shader("compute")]
[numthreads(1,1,1)]
void main(){
    Linear<A,B,3,3> m;
    Area3<B> x;
    let invalid = exteriorSquare(m,x);
}
