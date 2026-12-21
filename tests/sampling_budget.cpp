#include "almond/math/monte_carlo/budget.hpp"
#include "sampling_cases.hpp"
namespace almond::math::tests
{
	auto sampling_budget() -> bool
	{
		using namespace monte_carlo;
		std::array<Request, 32> requests{};
		std::array<double, 32> values{};
		unsigned calls = 0, pilot = 0;
		auto execute = [&](std::size_t batch, unsigned limit, double tolerance)
		{
			calls = pilot = 0;
			return adaptive({92, 4}, std::array{.25, .75}, Budget{limit, 4, 11, tolerance},
			                std::span{requests}.first(batch), std::span{values}.first(batch),
			                [&](std::span<const Request> input, std::span<double> out)
			                {
								for (std::size_t i = 0; i < input.size(); ++i)
								{
									++calls;
									const auto& r = input[i];
									pilot += r.pilot;
									out[i] = (r.pilot ? 1e6 : 0.) + r.parameter * (r.stratum ? 1. : 2.);
								}
							});
		};
		auto early = execute(1, 5, 0);
		if (!early || calls != 5 || pilot != 5 || early->stop != Stop::exhausted || early->estimate ||
		    early->pilot_calls != 5)
			return false;
		auto exact = execute(32, 23, 0);
		if (!exact || !exact->estimate || calls != 23 || pilot != 8 || exact->calls != 23 ||
		    exact->estimate->units != 15 || exact->estimate->value > 2 || exact->stop != Stop::exhausted)
			return false;
		const auto a = execute(1, 512, .03), b = execute(7, 512, .03), c = execute(32, 512, .03);
		if (!a || !b || !c || a->stop != Stop::target_reached || b->stop != a->stop || c->stop != a->stop ||
		    a->calls != b->calls || a->calls != c->calls || calls != c->calls || pilot != 8 || a->calls >= 512 ||
		    a->calls <= 19)
			return false;
		return a->estimate->value == b->estimate->value && a->estimate->value == c->estimate->value &&
		       a->estimate->standard_error == b->estimate->standard_error &&
		       b->estimate->standard_error == c->estimate->standard_error && *a->estimate->standard_error <= .03;
	}
} // namespace almond::math::tests
