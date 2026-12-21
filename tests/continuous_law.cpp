#include "cases/distributions.hpp"

namespace almond::math::tests
{
	auto continuous_laws() -> bool
	{
		using namespace cases::distributions;
		using probability::ContinuousLaw;
		constexpr auto inf = std::numeric_limits<double>::infinity();
		if (ContinuousLaw::normal(domain, inf, 1) || ContinuousLaw::normal(domain, 1, 0) ||
		    ContinuousLaw::lognormal(domain, 0, -1) || ContinuousLaw::exponential(domain, 0))
			return false;
		const auto models = laws();
		const auto& normal = models[0];
		if (std::abs(*normal.quantile(.975) - 1.959963984540054) > 1e-14 ||
		    std::abs(*normal.quantile(1e-12) + 7.034483825301132) > 1e-13 ||
		    std::abs(*normal.survival(8) / 6.220960574271784e-16 - 1) > 1e-13 || normal.cdf(0) != .5 ||
		    normal.quantile(0) != -inf || normal.sample({}, {0, 0, ~0u}) || !std::isfinite(normal.log_pdf(100).value) ||
		    models[1].quantile(.5) != 1 || models[1].log_pdf(0).value != -inf || models[2].pdf(0).value() != 2 ||
		    std::abs(*models[2].quantile(.5) - std::log(2.) / 2) > 1e-15 ||
		    std::abs(*models[2].cdf(1e-18) / 2e-18 - 1) > 1e-14)
			return false;
		for (auto& law : models)
		{
			if (law.quantile(1) != inf || law.transform(0) || law.transform(1) || law.quantile(-1))
				return false;
			for (double p : {1e-12, .01, .5, .9, 1. - 1e-12})
			{
				const double x = *law.quantile(p);
				if (std::abs(*law.cdf(x) - p) > 1e-14 || std::abs(*law.survival(x) - (1 - p)) > 1e-14)
					return false;
			}
		}
		Summary stats;
		for (unsigned i = 0; i < size; ++i)
			for (std::size_t k = 0; k < 3; ++k)
			{
				const auto draw = sample(models, k, i);
				if (!draw || !draw->weight.valid())
					return false;
				stats.add(k, draw->value);
			}
		return stats.valid();
	}
} // namespace almond::math::tests
