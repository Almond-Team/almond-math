#include "almond/math/monte_carlo/importance.hpp"
#include "almond/math/sampling/geometric.hpp"
#include "sampling_cases.hpp"

namespace almond::math::tests
{
	auto importance() -> bool
	{
		using namespace monte_carlo;
		using namespace probability;
		constexpr auto full = Coverage::assumed_complete;
		constexpr Support s{4, 5};
		using G = sampling::Geometric<>;
		Importance<Measure::solid_angle> scalar{s, full};
		Importance<Measure::solid_angle, 3> rgb{s, full};
		const auto color = linalg::make_vec(1., .5, 2.);
		for (unsigned i = 0; i < 128; ++i)
		{
			auto a = G::sphere(s, double(i) / 128, .2);
			auto b = G::cosine_hemisphere(s, double(i) / 128, .2);
			if (!a || !b || !scalar.add(1, a->weight) || !rgb.add(scale(color, b->value.coordinates()[2]), b->weight))
				return false;
		}
		if (!scalar.estimate() || !rgb.estimate() || std::abs(*scalar.estimate() - 4 * std::numbers::pi) > 1e-12 ||
		    linalg::length(*rgb.estimate() - scale(color, std::numbers::pi)) > 1e-12)
			return false;
		using Sum = Importance<Measure::counting>;
		Sum sum{s, full};
		for (unsigned i = 0; i < 4; ++i)
			if (!sum.add(i ? 6. : 1., Mass<>::make(s, i ? .75 : .25)))
				return false;
		if (sum.estimate() != 7. || sum.count() != 4 || !sum.probe(0, Mass<>::outside(s)) ||
		    sum.probe(1, Mass<>::outside(s)) || sum.estimate().error() != Error::missing_support)
			return false;
		Sum gap{s, Coverage::known_gap};
		if (gap.add(1, Mass<>::make(s, 1)) || gap.estimate().error() != Error::missing_support)
			return false;
		for (auto p :
		     {Mass<>::make({}, .25), Mass<>::make(s, NAN), Mass<>::make(s, 2), Mass<>::make(s, 0), Mass<>::outside(s)})
		{
			Sum failure{s, full};
			if (!failure.add(1, Mass<>::make(s, 1)) || failure.add(0, p) || failure.estimate())
				return false;
		}
		Sum bad{s, full};
		return !bad.add(INFINITY, Mass<>::make(s, 1)) && !bad.estimate();
	}
} // namespace almond::math::tests
