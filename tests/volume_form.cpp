#include "almond/math/exterior/map.hpp"
#include "almond/math/exterior/volume.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool volume_form()
	{
		using namespace exterior;
		using V = VectorSpace<2>;
		auto g = linalg::identity<V, double>();
		g(1, 1) = 9;
		auto metric = linalg::Metric<V, double>::make(g).value();
		auto v = volume(metric).value();
		auto neg = volume(metric, Orientation::negative).value();
		Form<V, 0, double> one;
		one.at({}) = 1;
		auto star = hodge_star(metric, one).value();
		g(1, 1) = 1;
		auto unit = volume(*linalg::Metric<V, double>::make(g)).value();
		g(0, 0) = -2;
		g(1, 1) = 3;
		return std::abs(v.form[0] - 3) < 1e-12 && std::abs(v.multivector[0] - 1. / 3) < 1e-12 &&
		       *v.component({1, 0}) == neg.form[0] && star[0] == v.form[0] && pullback(g, unit.form)[0] == -6 &&
		       !volume(*linalg::Metric<V, double>::make(g));
	}
} // namespace almond::math::tests
