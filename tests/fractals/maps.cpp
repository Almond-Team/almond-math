#include "almond/math/dynamics/maps.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_maps() -> bool
	{
		using namespace dynamics;
		using linalg::make_vec;
		double x = -.25, y = .5;
		auto check = [&](auto map, auto p, auto calc)
		{
			auto v = make_vec(x, y);
			for (int i = 0; i < 4; ++i)
			{
				auto next = calc(v[0], v[1]);
				v = iterate(v, p, 1, map);
				if (std::abs(v[0] - next[0]) + std::abs(v[1] - next[1]) > 1e-12)
					return false;
			}
			return true;
		};
		return iterate(.25, 2., 2, Logistic{}) == .46875 &&
		       check(Henon{}, std::array{1.4, .3},
		             [](double a, double b)
		             {
						 return std::array{b + 1 - 1.4 * std::pow(a, 2.), .3 * a};
					 }) &&
		       check(CliffordMap{}, std::array{1., 2., 3., 4.},
		             [](double a, double b)
		             {
						 return std::array{3 * std::cos(a) + std::sin(b), 4 * std::cos(2 * b) + std::sin(2 * a)};
					 }) &&
		       check(DeJong{}, std::array{1., 2., 3., 4.},
		             [](double a, double b)
		             {
						 return std::array{std::sin(b) - std::cos(2 * a), std::sin(3 * a) - std::cos(4 * b)};
					 }) &&
		       check(Ikeda{}, std::array{.9, .4, 6.},
		             [](double a, double b)
		             {
						 double t = .4 - 6 / (1 + a * a + b * b);
						 return std::array{1 + .9 * (a * std::cos(t) - b * std::sin(t)),
						                   .9 * (b * std::cos(t) + a * std::sin(t))};
					 }) &&
		       check(Gingerbreadman{}, 1.,
		             [](double a, double b)
		             {
						 return std::array{(a < 0 ? -a : a) - b + 1, a};
					 });
	}
} // namespace almond::math::tests
