#include "almond/math/fractals/distance.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_distance() -> bool
	{
		using namespace fractals;
		const auto x = linalg::make_vec(2., 0., 0.);
		const SphereField<double> sphere;
		auto center = differential(sphere, linalg::Vec3<double>{}, .001);
		auto outer = differential(sphere, x, .001);
		if (!center || center->sample.value != -1 || center->normal() || center->gradient || !outer ||
		    outer->sample.value != 1 || outer->normal()->coordinates()[0] != 1 ||
		    outer->directional(geometry::Direction<double>{x}) != 2)
			return false;
		const auto field = SpatialField<double>{{Family3::mandelbulb}};
		const auto composite = field_min(sphere, field);
		const auto grad = differential(
			[&](auto p)
			{
				return sphere(p);
			},
			x, .0001);
		auto lower = [](auto) -> FieldValue<double>
		{
			return Distance<double>{.5, Guarantee::lower_bound};
		};
		return field(x)->kind == Guarantee::heuristic && composite(x)->kind == Guarantee::heuristic &&
		       field_min(lower, lower)(x)->kind == Guarantee::lower_bound &&
		       !Distance<double>{-1, Guarantee::lower_bound}.valid() && grad && grad->gradient &&
		       std::abs((*grad->gradient)[0] - 1) < 1e-10 && !differential(composite, x, 0.)->gradient;
	}
} // namespace almond::math::tests
