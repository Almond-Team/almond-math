#include <array>

#include "almond/math/dynamics.hpp"
#include "almond/math/fractals.hpp"
#include "almond/math/numbers/extension.hpp"
using namespace almond::math;
using C = numbers::Complex<double>;
static_assert(dynamics::iterate(C{}, C{-2.}, 2, fractals::Quadratic{}) == C{2.});

namespace
{
	struct Memory
	{
		C z, previous;
	};
	constexpr auto map = dynamics::Recurrence{[](const std::array<double, 2>& point, double, dynamics::StepIndex)
	                                          {
												  return Memory{C{point[0]}, C{point[1]}};
											  },
	                                          [](const Memory& state, double p, dynamics::StepIndex)
	                                          {
												  return Memory{state.z * state.z + C{p} * state.previous, state.z};
											  }};
	constexpr auto first = map.initialize(std::array{1., 2.}, 0.5, 0);
	constexpr auto second = map.step(first, 0.5, 0);
	constexpr auto third = dynamics::iterate(first, 0.5, 2, map.step);
	static_assert(second.z == C{2.} && second.previous == C{1.} && third.z == C{4.5} && third.previous == C{2.});
	constexpr auto draw = dynamics::sampled(
		[](int a, int, dynamics::StepIndex, int b)
		{
			return a + b;
		},
		[](dynamics::StepIndex i)
		{
			return static_cast<int>(2 * i + 1);
		});
	static_assert(dynamics::iterate(0, 0, 3, draw) == 9);
} // namespace

auto continued_orbit() -> bool
{
	using namespace almond::math::dynamics;
	const Recurrence map{[](int x, int, StepIndex)
	                     {
							 return x;
						 },
	                     [](int x, int step, StepIndex)
	                     {
							 return x + step;
						 }};
	const auto test = [](int x, StepIndex)
	{
		return Criteria{false, x > 2};
	};
	const Identity id{1, 7, 0, 0};
	const auto first = save(id, 0, trace(map, 0, 1, 2, test));
	const auto next = resume(first, id, 0, 3, map, 1, test);
	return first.orbit.stop == Stop::budget && next && next->orbit.stop == Stop::escaped && next->orbit.index == 3;
}

auto main() -> int
{
	if (!continued_orbit())
		return 2;
	return dynamics::iterate(C{0., 1.}, C{}, 1, fractals::Quadratic{}) == C{-1.} ? 0 : 1;
}
