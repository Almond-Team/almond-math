#include "almond/math/fractals/march.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_march() -> bool
	{
		using namespace fractals;
		using R = geometry::Ray<double>;
		auto ray = [](double y)
		{
			const auto axis =
				geometry::UnitDirection<double>::make(geometry::Direction<double>{linalg::make_vec(1., 0., 0.)})
					.value();
			return R::make(geometry::Point<double>{linalg::make_vec(-2., y, 0.)}, axis).value();
		};
		const SphereField<double> sphere;
		const auto hit = march(ray(0), sphere);
		const auto miss = march(ray(2), sphere);
		const auto over = [](auto x) -> FieldValue<double>
		{
			return Distance<double>{4 * (std::abs(x[0]) - .01)};
		};
		const auto thin = march(ray(0), over, {0, 4, .0001});
		const auto exhausted = march(ray(0), sphere, {0, 5, .001, 1, 1});
		const auto refined = march(ray(0),
		                           [](auto x) -> FieldValue<double>
		                           {
									   return Distance<double>{-2 * (x[0] + 1)};
								   },
		                           {0, 4, .0001});
		auto lower = march(ray(0),
		                   [](auto) -> FieldValue<double>
		                   {
							   return Distance<double>{0, Guarantee::lower_bound};
						   });
		if (hit.t != 1 || hit.result != Intersection::approximate_hit || miss.result != Intersection::proven_miss ||
		    thin.result != Intersection::unknown || thin.stop != RayStop::end ||
		    exhausted.stop != RayStop::budget_exhausted || exhausted.result != Intersection::unknown ||
		    refined.t != 1 || refined.refined != 1 || lower.result != Intersection::unknown ||
		    lower.stop != RayStop::unresolved || march(ray(0), sphere, {2, 1}).stop != RayStop::invalid)
			return false;
		using Input = dynamics::Sample<R>;
		using Output = dynamics::Sample<March<double>>;
		const std::array in{Input{3, ray(0)}, Input{9, ray(2)}, Input{10, ray(.6)}};
		std::array<Output, 3> out{};
		std::array<size_t, 3> work{};
		if (!march_batch(StridedSpan<const Input>::make(std::span{in}, 3).value(),
		                 StridedSpan<Output>::make(std::span{out}, 3).value(), work, sphere))
			return false;
		for (unsigned i = 0; i < 3; ++i)
		{
			auto reference = march(in[i].value, sphere);
			if (out[i].id != in[i].id || out[i].value.t != reference.t || out[i].value.samples != reference.samples ||
			    out[i].value.result != reference.result)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
