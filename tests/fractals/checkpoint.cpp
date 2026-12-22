#include <array>

#include "almond/math/dynamics.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_checkpoint() -> bool
	{
		using namespace dynamics;
		using State = std::array<double, 2>;
		StepIndex calls = 0;
		const Recurrence map{[](int, double, StepIndex)
		                     {
								 return State{0., 0.};
							 },
		                     [&](State x, double p, StepIndex i)
		                     {
								 ++calls;
								 return State{x[0] + p * (i + 1), x[1] + (i + 1)};
							 }};
		constexpr Identity id{9, 27, 42, 13};
		const auto watch = observe<State>(
			{true, true, true, true, 4}, std::identity{},
			[](State s)
			{
				return s[0];
			},
			[](State a, State b)
			{
				return std::abs(a[0] - b[0]);
			});
		for (StepIndex horizon : {64, 512})
		{
			const auto check = [horizon](State, StepIndex i)
			{
				return Criteria{false, i == horizon};
			};
			const auto start = save(id, 3, trace(map, 0, 2., 64, check, watch));
			calls = 0;
			if (resume(start, id, 4, 256, map, 2., check).error() != ResumeError::missing_channel ||
			    resume(start, id, 1, 32, map, 2., check).error() != ResumeError::earlier_limit ||
			    resume(start, {9, 27, 43, 13}, 1, 256, map, 2., check).error() != ResumeError::changed_input ||
			    resume(start, {8, 27, 42, 13}, 1, 256, map, 2., check) ||
			    resume(start, id, 3, 64, map, 2., check)->orbit.observations.samples != 65 || calls)
				return false;
			const auto continued = resume(start, id, 3, 256, map, 2., check);
			if (!continued || calls != (horizon == 64 ? 0 : 192) || start.orbit.observations.history.size() != 65)
				return false;
			const auto reference = trace(map, 0, 2., 256, check, watch);
			const auto& r = continued->orbit;
			if (r.stop != reference.stop || r.index != reference.index || r.last != reference.last ||
			    r.transitions != reference.transitions || r.observations.history != reference.observations.history ||
			    r.observations.samples != reference.observations.samples ||
			    r.observations.recent != reference.observations.recent ||
			    r.observations.maximum != reference.observations.maximum)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
