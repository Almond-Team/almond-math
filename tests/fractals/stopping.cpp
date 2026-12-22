#include <limits>

#include "almond/math/dynamics.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_stopping() -> bool
	{
		using namespace dynamics;
		int steps = 0;
		const Recurrence map{[](double x, int mode, StepIndex) -> Checked<double>
		                     {
								 if (mode < 0)
									 return std::unexpected(Fault::invalid_parameters);
								 return x;
							 },
		                     [&](double x, int mode, StepIndex i) -> Checked<double>
		                     {
								 ++steps;
								 if (i == 2 && mode == 1)
									 return std::numeric_limits<double>::infinity();
								 if (i == 2 && mode == 2)
									 return std::unexpected(Fault::singular);
								 if (i == 2 && mode == 3)
									 return std::unexpected(Fault::precision_loss);
								 return x + 1.;
							 }};
		const auto exit = [](double x, StepIndex)
		{
			return Criteria{false, x > 2.};
		};
		const auto bad = trace(map, 0., -1, 4, exit);
		if (bad.last || bad.stop != Stop::invalid_parameters || steps)
			return false;
		const auto nan = trace(map, std::numeric_limits<double>::quiet_NaN(), 0, 1, exit);
		if (nan.last || nan.stop != Stop::nonfinite || steps)
			return false;
		if (trace(map, 3., 0, 0, exit).stop != Stop::escaped || trace(map, 0., 0, 0, exit).stop != Stop::budget ||
		    steps)
			return false;
		const auto two = trace(map, 0., 0, 2, exit), three = trace(map, 0., 0, 3, exit);
		if (two.stop != Stop::budget || two.index != 2 || three.stop != Stop::escaped || three.transitions != 3 ||
		    steps != 5)
			return false;
		constexpr Stop failures[]{Stop::nonfinite, Stop::singular, Stop::precision_loss};
		for (int mode = 1; mode <= 3; ++mode)
		{
			const auto result = trace(map, 0., mode, 5, exit);
			if (result.last != 2. || result.index != 3 || result.transitions != 2 || result.stop != failures[mode - 1])
				return false;
		}
		for (int rank = 0; rank <= 3; ++rank)
		{
			const auto both = trace(map, 1., 0, 0,
			                        [rank](double, StepIndex)
			                        {
										return Criteria{rank == 0, rank <= 1, rank <= 2};
									});
			constexpr Stop order[]{Stop::converged, Stop::escaped, Stop::periodic, Stop::budget};
			if (both.stop != order[rank])
				return false;
		}
		return trace(map, 1., 0, 1,
		             [](double, StepIndex)
		             {
						 return Criteria{true, true, true, Fault::singular};
					 })
		           .stop == Stop::singular;
	}
} // namespace almond::math::tests
