#include "almond/math/monte_carlo/variance.hpp"
#include "sampling_cases.hpp"
namespace almond::math::tests
{
	auto variance_reduction() -> bool
	{
		using namespace monte_carlo;
		constexpr sampling::Stream stream{5, 17};
		const auto pair = antithetic(stream, 23,
		                             [](double x)
		                             {
										 return x;
									 });
		auto linear = [](double x)
		{
			return std::pair{x, x};
		};
		const auto control = controlled(stream, 17, Control{.5, 1.}, linear);
		unsigned calls = 0;
		const auto fit = controlled(stream, 17, .5, Pilot{{5, 18}, 13},
		                            [&](double x)
		                            {
										++calls;
										return std::pair{2 * x, x};
									});
		if (!pair || !control || !fit || pair->value != .5 || pair->units != 23 || pair->calls != 46 ||
		    pair->standard_error != 0 || control->value != .5 || control->standard_error != 0 || fit->value != 1 ||
		    fit->standard_error != 0 || fit->calls != 30 || fit->units != 17 || fit->pilot_calls != 13 || calls != 30 ||
		    controlled(stream, 5, .5, Pilot{stream, 13}, linear))
			return false;
		std::array<statistics::Moments<>, 2> observed;
		const auto mixed = stratified(stream, std::array{Stratum{.25, 4}, Stratum{.75, 7}},
		                              [&](std::size_t k, double u)
		                              {
										  observed[k].add(u).value();
										  return u;
									  });
		if (!mixed || mixed->calls != 11 || !mixed->standard_error ||
		    std::abs(mixed->value - .25 * observed[0].mean().value()[0] - .75 * observed[1].mean().value()[0]) > 1e-14)
			return false;
		const double se = std::sqrt(.0625 * observed[0].variance(0, statistics::Normalization::frequency).value() / 4 +
		                            .5625 * observed[1].variance(0, statistics::Normalization::frequency).value() / 7);
		const auto singleton = stratified(stream, std::array{Stratum{1., 1}},
		                                  [](std::size_t, double u)
		                                  {
											  return u;
										  });
		return std::abs(se - *mixed->standard_error) < 1e-14 && singleton && !singleton->standard_error;
	}
} // namespace almond::math::tests
