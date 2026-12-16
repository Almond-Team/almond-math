import almond.math.types;
import almond.math.ga.ega3;
import almond.math.ga.pga3;
using namespace almond;
struct F {};
struct G {};
[shader("compute")]
[numthreads(1,1,1)]
void main()
{
    ega3::Rotor rotor;
    pga3::Point p;
    let invalid = ega3::apply(rotor,p);
}
