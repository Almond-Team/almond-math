#include "almond/math/fractals/spatial.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_spatial() -> bool
	{
		using namespace fractals;
		using enum Family3;
		using V = linalg::Vec3<double>;
		const auto xyz = [](double x, double y = 0, double z = 0)
		{
			return linalg::make_vec(x, y, z);
		};
		for (double a : {.25, .5})
		{
			const auto v = xyz(a);
			const auto axis = xyz(0, 0, a);
			const auto equal = [](V x, V y)
			{
				return linalg::length(x - y) < 1e-10;
			};
			auto at = [&](Family3 family, V seed)
			{
				return SpatialMap<double>{family}.probe(seed, 1).value().state;
			};
			if (!equal(at(mandelbulb, axis).xyz, xyz(0, 0, a + std::pow(a, 8))) ||
			    !equal(at(mandelbox, v).xyz, xyz(9 * a)) || !equal(at(amazing_box, -v).xyz, xyz(-a, 0, 8 * a)) ||
			    !equal(at(kaleidoscope, -v).xyz, xyz(-1, 2 * a - 1, -1)) || !equal(at(apollonian, v).xyz, xyz(2 / a)))
				return false;
			const auto q = at(quaternion_julia, v);
			if (!equal(q.xyz, xyz(.2, .3, -.2)) || std::abs(q.w + .4 + a * a) > 1e-12)
				return false;
			const auto y = a + std::pow(a, 8);
			const auto z = SpatialMap<double>{hybrid}.probe(axis, 2).value();
			if (z.steps != 2 || !equal(z.state.xyz, xyz(0, 0, a + 2 * y / std::max(.25, y * y))))
				return false;
			for (auto f : {mandelbulb, mandelbox, amazing_box, quaternion_julia, kaleidoscope, apollonian, hybrid})
			{
				auto field = SpatialMap<double>{f};
				auto probe = field.probe(xyz(a, .125, -.0625), 3);
				if (!probe || !std::isfinite(probe->estimate) || probe->steps > 3)
					return false;
			}
		}
		return SpatialMap<double>{apollonian}.probe({}, 1).error() == NumericError::singular;
	}
} // namespace almond::math::tests
