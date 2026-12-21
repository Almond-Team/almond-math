#include "almond/math/roots.hpp"
#ifdef ALMOND_TEST_IMATH
#include <ImathRoots.h>
#endif
namespace
{
	using namespace almond::math::roots;
	auto quadratic_cases() -> bool
	{
		for (double factor : {1., 0x1p600, 0x1p-600, -0x1p600})
		{
			auto roots = quadratic(factor, -1.e8 * factor, factor);
			if (!roots || roots->kind != RealSet::pair || std::abs(roots->first - 1.e-8) > 1.e-20 ||
			    std::abs(roots->first * roots->second - 1) > 1.e-12)
				return false;
		}
		for (auto abc : {std::array{0., 0., 0.}, std::array{0., 0., 2.}, std::array{0., 2., -6.},
		                 std::array{1., -2., 1.}, std::array{1., -1.e8, 1.}, std::array{1., 0., 1.}})
		{
			const auto [a, b, c] = abc;
			auto r = quadratic(a, b, c);
			if (!r)
				return false;
#ifdef ALMOND_TEST_IMATH
			double out[2]{};
			const int n = IMATH_NAMESPACE::solveQuadratic(a, b, c, out);
			const auto expected = r->kind == RealSet::all   ? -1 :
			                      r->kind == RealSet::empty ? 0 :
			                      r->kind == RealSet::pair  ? 2 :
			                                                  1;
			if (n != expected)
				return false;
			if (n == 2 && out[0] > out[1])
				std::swap(out[0], out[1]);
			if ((n > 0 && out[0] != r->first) || (n == 2 && out[1] != r->second))
				return false;
#endif
		}
		return quadratic(0., 2., -6.).value().first == 3 && quadratic(0., 0., 0.).value().kind == RealSet::all &&
		       quadratic(0., 0., 2.).value().kind == RealSet::empty &&
		       quadratic(1., -2., 1.).value().kind == RealSet::repeated && quadratic(1., -2., 1.).value().first == 1 &&
		       quadratic(1., -2., std::nextafter(1., 2.)).value().kind == RealSet::empty &&
		       !quadratic(1., 0., std::numeric_limits<double>::infinity());
	}
	auto stopping() -> bool
	{

		Options<double> opt{1.e-6, 0, 1.e-12, 2, Criterion::both};
		auto scaled = [](double x)
		{
			return 1.e-20 * (x - 1);
		};
		auto limited = bisect(scaled, 0., 4., opt);
		if (limited.converged() || limited.reason != Stop::budget || limited.evaluations != 2 || !limited.bracket ||
		    limited.bracket->width != 4 || *limited.residual > 1.e-12)
			return false;
		opt.criterion = Criterion::residual;
		if (bisect(scaled, 0., 4., opt).reason != Stop::residual)
			return false;
		auto stuck = bisect(
			[](double x)
			{
				return x == 1 ? -1. : 1.;
			},
			1., std::nextafter(1., 2.), Options<double>{0, 0, 0, 9});
		return stuck.reason == Stop::stagnation && bisect(scaled, 2., 0.).reason == Stop::invalid_domain &&
		       bisect(
				   [](double)
				   {
					   return std::numeric_limits<double>::quiet_NaN();
				   },
				   0., 1.)
		               .reason == Stop::non_finite;
	}
	auto brackets() -> bool
	{

		const auto f = [](double x)
		{
			return x * x * x - 1;
		};
		const auto newton = safeguarded_newton(
			f,
			[](double x)
			{
				return 3 * x * x;
			},
			-1., 2., 0.);
		if (!newton.bisections)
			return false;
		for (auto r : {bisect(f, -1., 2.), brent(f, -1., 2.), newton})
		{
			if (!r.converged() || !r.bracket || r.bracket->lower > 1 || r.bracket->upper < 1 ||
			    r.bracket->width > 1.e-12)
				return false;
		}
		for (auto r : {brent(f, 1., 2.), bisect(f, 0., 1.), bisect(f, 1., 1.)})
			if (r.reason != Stop::exact || r.estimate != 1 || r.iterations != 0)
				return false;
		if (brent(
				[](double x)
				{
					return (x - 1) * (x - 1);
				},
				0., 2.)
		        .reason != Stop::not_bracketed)
			return false;
		std::size_t calls = 0;
		auto root = brent(
			[&](double x)
			{
				++calls;
				return x * x - 2;
			},
			0., 2.);
		return root.converged() && root.bracket && root.bracket->lower <= std::sqrt(2.) &&
		       root.bracket->upper >= std::sqrt(2.) && calls == root.evaluations && calls < 30;
	}
	auto local_cases() -> bool
	{

		const almond::math::polynomial::Polynomial<double, 2> p{{-2, 0, 1}};
		std::size_t calls = 0;
		auto f = [&](auto x)
		{
			++calls;
			auto y = x * x;
			return y - decltype(y){2.};
		};
		Options<double> options{1.e-12, 0, 1.e-14, 32, Criterion::both};
		auto n = newton(ad_probe<1>(f), 1., options);
		if (calls != n.evaluations || n.evaluations != n.first_derivatives || n.second_derivatives != 0)
			return false;
		calls = 0;
		auto h = halley(ad_probe<2>(f), 1., options);
		if (calls != h.evaluations || h.first_derivatives != calls || h.second_derivatives != calls)
			return false;
		calls = 0;
		auto s = secant(f, 1., 2., options);
		if (calls != s.evaluations || s.first_derivatives)
			return false;
		for (auto r :
		     {n, h, s, newton(polynomial_probe<1>(p), 1., options), halley(polynomial_probe<2>(p), 1., options)})
		{
			if (!r.converged() || !r.estimate || std::abs(*r.estimate - std::sqrt(2.)) > 1.e-12)
				return false;
		}
		return newton(polynomial_probe<1>(p), 0.).reason == Stop::singular_step &&
		       secant(f, -1., 1.).reason == Stop::singular_step &&
		       halley(
				   [](double)
				   {
					   return std::array{1., 1., 2.};
				   },
				   1.)
		               .reason == Stop::singular_step;
	}
} // namespace
auto root_cases() -> bool
{
	return local_cases() && brackets() && stopping() && quadratic_cases();
}
