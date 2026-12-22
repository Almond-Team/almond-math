#include "almond/math/dynamics/tangent.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_tangent() -> bool
	{
		using namespace dynamics;
		using V = linalg::Vec<double, 1>;
		auto twice = [](V x, StepIndex = 0)
		{
			return x * 2.;
		};
		auto x = linalg::make_vec(1.);
		auto jac = [&](V a, auto)
		{
			return local_jacobian(twice, a, 1. / 1024, 1e-8);
		};
		auto j = jac(x, 0);
		auto g = lyapunov(x, 0, 10, 1., twice, jac);
		if (!j || (*j)(0, 0) != 2 || stability(*j) != Stability::repelling || !g ||
		    std::abs(g->rates[0] - std::log(2.)) > 1e-13)
			return false;
		auto kink = local_jacobian(
			[](V v)
			{
				return linalg::make_vec(std::abs(v[0]));
			},
			V{}, .01, .01);
		auto z = lyapunov(x, 0, 10, 1., twice,
		                  [](V, auto)
		                  {
							  return std::expected<linalg::Mat<1, 1, double>, TangentError>{};
						  });
		auto m = local_jacobian(
			[](auto v)
			{
				return linalg::make_vec(v[0] * 2, v[1] * .5);
			},
			linalg::make_vec(0., 0.), .1, .01);
		auto q = lyapunov(x, 2, 5, .5, twice, jac);
		return q && q->duration == 2.5 && std::abs(q->rates[0] - 2 * std::log(2.)) < 1e-13 && m &&
		       stability(*m) == Stability::saddle && !kink && kink.error() == TangentError::kink && !z &&
		       z.error() == TangentError::collapsed;
	}
} // namespace almond::math::tests
