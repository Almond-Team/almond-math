import almond.math.types;
import almond.math.linalg;
import almond.math.algebra_types;
import almond.math.transforms;
import almond.math.algebra_groups;
import almond.math.numeric;
import almond.math.pose;
using namespace almond;
struct A {};struct B {};
[shader("compute")]
[numthreads(1,1,1)]
void main(){
    Rigid<A,B> p; Twist<A> v;
    let invalid = leftUpdate(p,v);
}
