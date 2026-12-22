#include "almond/math/fractals/critical.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_critical() -> bool
	{
		using namespace fractals;
		using C = numbers::Complex<double>;
		const std::array coefficients{C{3}, C{-3}, C{}, C{1}};
		const auto p = polynomial::PolynomialView<C>::make(coefficients, 4).value();
		const std::array seeds{C{1}, C{-1}};
		const auto watch = dynamics::observe<C>(
			{true, false, false}, std::identity{},
			[](C)
			{
				return 0.;
			},
			[](C, C)
			{
				return 0.;
			});
		auto r = critical_orbits<double>(p, seeds, 2, {EscapeRule::threshold, 8.}, watch);
		if (r.size() != 2 || r[0].observations.history != std::vector{C{1}, C{1}} ||
		    r[1].observations.history != std::vector{C{5}, C{113}} || escaped(r, Combine::any) != true ||
		    escaped(r, Combine::all) != false)
			return false;
		r[0].stop = dynamics::Stop::nonfinite;
		return !escaped(r, Combine::any).has_value();
	}
} // namespace almond::math::tests
