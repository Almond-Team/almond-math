#include <numbers>

#include "almond/math/fractals/fold.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_fold() -> bool
	{
		using namespace fractals;
		using enum Transform3;
		using F = Fold<double>;
		using V = F::V;
		const auto x = linalg::make_vec(1., 0., 0.), y = linalg::make_vec(0., 1., 0.);
		const F boxfold{box}, move{translation, 0, 0, x}, flip{plane, 0, 0, x}, spherical{sphere, .5, 1};
		const std::array first{boxfold, move}, second{move, boxfold};
		const auto p = almond::math::scale(x, 3.);
		auto near = [](const auto& a, V b)
		{
			return a && linalg::length(*a - b) < 1e-12;
		};
		return near(transform_sequence<double>(p, first), V{}) &&
		       near(transform_sequence<double>(p, second), almond::math::scale(x, -2.)) && near(flip(-x), x) &&
		       near(flip(y), y) && near(boxfold(x), x) && near(spherical(x), x) &&
		       near(spherical(almond::math::scale(x, .5)), almond::math::scale(x, 2.)) && near(spherical({}), {}) &&
		       F{inversion}(V{}).error() == NumericError::singular && near(F{inversion}(p), x / 3.) &&
		       near(F{radial, 2}(V{}), {}) && near(F{radial, 2}(p), almond::math::scale(x, 9.)) &&
		       near(F{rotation, std::numbers::pi / 2}(x), y) && near(F{angles, 1, 2}(y), -x) &&
		       near(F{scale, 3}(x), p) && near(F{permutation, 1, 1, {}, {1, 0, 2}}(x), y) &&
		       !F{permutation, 1, 1, {}, {1, 1, 2}}(x) && !F{sphere, 2, 1}(x) && !F{plane}(x);
	}
} // namespace almond::math::tests
