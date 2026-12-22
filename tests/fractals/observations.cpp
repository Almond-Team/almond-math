#include "almond/math/dynamics.hpp"
#include "almond/math/fractals/traps.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_observations() -> bool
	{
		using namespace dynamics;
		const Recurrence map{[](double x, double, StepIndex)
		                     {
								 return x;
							 },
		                     [](double x, double d, StepIndex i)
		                     {
								 return -x + (i == 1 ? d : 0.);
							 }};
		const auto no_stop = [](double, StepIndex)
		{
			return Criteria{};
		};
		const auto watch = [](Channels channels)
		{
			return observe<double>(
				channels, std::identity{},
				[](double x)
				{
					return std::abs(x - 1.);
				},
				[](double x, double y)
				{
					return std::abs(x - y);
				});
		};
		Channels c{true, true, true, true, 2, 0., true};
		const auto r = trace(map, 1., 0., 12, no_stop, watch(c));
		const auto& a = r.observations;
		if (r.stop != Stop::periodic || !a.repetition || a.repetition->period != 2 || a.repetition->approximate ||
		    a.minimum != 0. || a.maximum != 2. || a.history != std::vector{1., -1., 1.})
			return false;
		c.initial = c.terminal = false;
		c.tolerance = 1e-5;
		auto b = trace(map, 1., 1e-6, 10, no_stop, watch(c));
		if (b.observations.history != std::vector{-1.} || !b.observations.repetition ||
		    !b.observations.repetition->approximate)
			return false;
		c.stop_on_repeat = false;
		auto passive = trace(map, 1., 0., 11, no_stop, watch(c));
		if (passive.last != trace(map, 1., 0., 11, no_stop).last || passive.index != 11)
			return false;
		c.window = 1;
		if (trace(map, 1., 0., 11, no_stop, watch(c)).observations.repetition)
			return false;
		c.tolerance = -1.;
		if (trace(map, 1., 0., 11, no_stop, watch(c)).stop != Stop::invalid_parameters)
			return false;
		using namespace geometry;
		using fractals::trap_distance;
		linalg::Vec<double, 3> v{}, axis{};
		v[0] = 3;
		v[1] = 4;
		axis[0] = 2;
		const Point<double> x{v}, origin{};
		const auto line = Line<double>::through(origin, Point<double>{axis});
		const auto plane = Plane<double>::make(Normal<double>{axis}, 2.);
		linalg::Vec<double, 2> u{};
		u[0] = 3;
		u[1] = 4;
		using P = Point<double, void, 2>;
		return line && plane && trap_distance(x, origin) == 5. && trap_distance(x, origin, 6.) == 1. &&
		       trap_distance(P{u}, P{}, 2.) == 3. && trap_distance(x, *line) == 4. && trap_distance(x, *plane) == 4.;
	}
} // namespace almond::math::tests
