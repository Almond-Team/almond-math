#include "almond/math/dynamics/returns.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_returns() -> bool
	{
		using namespace dynamics;
		std::array<double, 8> xs{};
		std::array params{2., 3.};
		unsigned calls = 0;
		auto a = bifurcation<double, double>(params, .5, 20, 8, Logistic{},
		                                     [&](size_t i, double, auto step, double y)
		                                     {
												 ++calls;
												 if (!i)
													 xs[step - 21] = y;
											 });
		auto p = return_period<double>(xs, 4, 0.);
		if (!a || !p || calls != 16 || xs[0] != .5 || p->steps != 1 || p->residual != 0)
			return false;
		using namespace calculus::ode;
		Options<double> o;
		o.maximum = .01;
		o.atol = o.rtol = 1e-11;
		auto pi = std::acos(-1.);
		int n = 0;
		bool ok = true;
		auto r = poincare(
			0., 2 * pi, linalg::make_vec(0., 1.),
			[](auto, auto v)
			{
				return linalg::make_vec(-v[1], v[0]);
			},
			o,
			[](auto, auto v)
			{
				return v[1];
			},
			Direction::rising,
			[&](double t, auto v, double error)
			{
				++n;
				ok &= std::abs(t - 1.5 * pi) < 1e-8 && std::abs(v[0] - 1) < 1e-8 && error < 1e-10;
			});
		o.initial = o.maximum = .25;
		auto edge = poincare(
			0., 1., 0.,
			[](double, double)
			{
				return 1.;
			},
			o,
			[](double t, double)
			{
				return t - .5;
			},
			Direction::rising,
			[&](double t, double, double)
			{
				++n;
				ok &= t == .5;
			});
		return n == 2 && ok && r.status == Status::complete && edge.status == Status::complete;
	}
} // namespace almond::math::tests
