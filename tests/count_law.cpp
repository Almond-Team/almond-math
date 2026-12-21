#include "almond/math/probability/count_law.hpp"

namespace almond::math::tests
{
	namespace
	{
		using probability::CountLaw;
		constexpr probability::Support domain{7, 1};
		constexpr double inf = std::numeric_limits<double>::infinity();

		auto moments(const CountLaw& law, double mean, double variance, double cumulant4) -> bool
		{
			// Fixed protocol. Six standard errors per mean and known-centre second moment.
			constexpr unsigned repeats = 16, count = 4096;
			constexpr double samples = double(repeats) * count;
			double sum = 0, squares = 0;
			for (unsigned r = 0; r < repeats; ++r)
				for (unsigned i = 0; i < count; ++i)
				{
					const auto point = law.sample({123456789, r}, {i});
					if (!point || !point->weight.valid() || point->weight.value() <= 0)
						return false;
					const double delta = static_cast<double>(point->value) - mean;
					sum += delta;
					squares += delta * delta;
				}
			return std::abs(sum / samples) < 6 * std::sqrt(variance / samples) &&
			       std::abs(squares / samples - variance) <
			           6 * std::sqrt((cumulant4 + 2 * variance * variance) / samples);
		}
		auto tails(const CountLaw& law) -> bool
		{
			if (law.pmf(-1).value() != 0 || law.log_pmf(-1).value != -inf || law.cdf(-.25) != 0. ||
			    law.cdf(inf) != 1. || law.quantile(-.1) || law.quantile(1.1) || law.quantile(0) != 0.)
				return false;
			for (double q : {1e-12, .01, .5, .75, 1. - 1e-12})
			{
				const auto k = law.quantile(q);
				if (!k || *law.cdf(*k) < q || *law.cdf(*k - 1) >= q ||
				    std::abs(*law.cdf(*k) + *law.survival(*k) - 1) > 1e-14)
					return false;
			}
			return true;
		}
	} // namespace

	auto count_laws() -> bool
	{
		if (CountLaw::geometric(domain, 0) || CountLaw::poisson(domain, -1) || CountLaw::poisson(domain, inf) ||
		    CountLaw::binomial(domain, 3, 1.1) || CountLaw::geometric(domain, std::numeric_limits<double>::quiet_NaN()))
			return false;
		for (auto point : {*CountLaw::binomial(domain, 3, 0), *CountLaw::geometric(domain, 1),
		                   *CountLaw::poisson(domain, 0), *CountLaw::binomial(domain, 0, .7)})
			if (point.pmf(0).value() != 1 || point.quantile(1) != 0. || point.sample({}, {})->value != 0 ||
			    point.log_pmf(1).value != -inf)
				return false;
		if (CountLaw::binomial(domain, 8, 1)->quantile(0) != 8.)
			return false;
		const auto bin = *CountLaw::binomial(domain, 12, .25);
		const auto geo = *CountLaw::geometric(domain, .5);
		const auto poisson = *CountLaw::poisson(domain, 2);
		for (int k = 0; k < 12; ++k)
		{
			const auto ratio = [k](const CountLaw& law)
			{
				return law.pmf(k + 1).value() / law.pmf(k).value();
			};
			if (std::abs(ratio(bin) - (12. - k) / (3 * (k + 1))) > 1e-13 || std::abs(ratio(geo) - .5) > 1e-13 ||
			    std::abs(ratio(poisson) - 2. / (k + 1)) > 1e-13)
				return false;
		}
		if (!tails(bin) || !tails(geo) || !tails(poisson) || geo.quantile(1) != inf || bin.quantile(1) != 12. ||
		    std::abs(*poisson.survival(19) / 6.443731393112095e-14 - 1) > 1e-12 ||
		    std::abs(*geo.survival(99) / 0x1p-100 - 1) > 1e-12 || std::abs(*bin.survival(11) / 0x1p-24 - 1) > 1e-12 ||
		    !std::isfinite(poisson.log_pmf(2000).value))
			return false;
		return moments(bin, 3, 2.25, 2.25 * (1 - 6 * .25 * .75)) && moments(geo, 1, 2, 26) && moments(poisson, 2, 2, 2);
	}
} // namespace almond::math::tests
