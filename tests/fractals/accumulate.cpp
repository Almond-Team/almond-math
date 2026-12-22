#include "almond/math/fractals/accumulation.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_accumulate() -> bool
	{
		using namespace fractals;
		using A = Accumulation<2, 3>;
		const A::Knots knots{0, .5, 1};
		const statistics::AxisBins x{{-1, 3}};
		auto a = A::make(7, knots, {x, x}).value();
		auto b = a.block(12, 0, 2);
		const auto white = linalg::make_vec(1., 1., 1.);
		const A::Colors colors{A::RGB{}, white, A::RGB{}};
		if (!b.observe({}, 0, 1) || !b.observe({}, 1, 1) || a.deliver(b) != true || a.deliver(b) != false ||
		    a.deliver(a.block(12, 1, 3)) != false || a.grid().cells()[0].count != 2 ||
		    linalg::length(a.color_sum(0, knots, colors).value()) != 0 ||
		    a.color_sum(0, {0, .2, 1}, colors).error() != NumericError::unavailable)
			return false;
		auto next = a.block(12, 2, 4);
		if (!next.observe({}, .25, 2) || a.deliver(next) != true || (*a.color_sum(0, knots, colors))[0] != 1 ||
		    (*a.color_sum(0, knots, {white, A::RGB{}, white}))[0] != 3)
			return false;
		auto orbit = a.block(91, 0, 16);
		const auto bands = std::array{Band{1, 3, 0}, Band{3, 5, 1}};
		bool ok = true;
		auto report = visits(
			91,
			[](auto)
			{
				return numbers::Complex<double>{1};
			},
			16, bands, Retention::replay,
			[&](auto v)
			{
				ok &= bool(orbit.observe(v));
			});
		return ok && report && report->visits == 2 && a.deliver(orbit) == true && a.deliver(orbit) == false &&
		       a.grid().cells()[0].count == 5 && a.grid().cells()[0].sums[1] == 3;
	}
} // namespace almond::math::tests
