#include "almond/math/probability/univariate.hpp"

namespace almond::math::tests
{
	auto univariate_laws() -> bool
	{
		using namespace probability;
		constexpr Support domain{49, 1};
		constexpr auto nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
		if (Uniform::make(domain, 1, 1) || Uniform::make(domain, 2, 1) || Uniform::make(domain, -inf, 0) ||
		    Bernoulli::make(domain, nan) || Bernoulli::make(domain, -.1) || Bernoulli::make(domain, 1.1) ||
		    DiscreteUniform::make(domain, 0))
			return false;
		const auto law = *Uniform::make(domain, -1, 3);
		if (law.pdf(-1).value() != .25 || law.pdf(3).value() != .25 || law.pdf(-2).status() != WeightStatus::outside ||
		    law.log_pdf(4).value != -inf || law.log_pdf(0).value != std::log(.25) || law.cdf(-inf) != 0. ||
		    law.cdf(1) != .5 || law.cdf(inf) != 1. || law.quantile(0) != -1. || law.quantile(1) != 3. ||
		    law.quantile(nan) || law.quantile(1.1) || law.cdf(nan))
			return false;
		const auto uniform = *DiscreteUniform::make(domain, 7);
		for (int i = 0; i < 7; ++i)
		{
			const auto jump = double(i + 1) / 7;
			if (uniform.pmf(i).value() != 1. / 7 || uniform.cdf(i) != jump || uniform.cdf(i + .5) != jump ||
			    uniform.quantile(jump) != double(i) ||
			    (i < 6 && uniform.quantile(std::nextafter(jump, 1.)) != double(i + 1)))
				return false;
		}
		if (uniform.quantile(0) != 0. || uniform.quantile(1) != 6. || uniform.cdf(-.25) != 0. ||
		    uniform.log_pmf(-1).value != -inf || uniform.sample({}, {}, 0).error() != NumericError::no_convergence)
			return false;
		const auto coin = *Bernoulli::make(domain, .25);
		if (coin.cdf(0) != .75 || coin.cdf(.999) != .75 || coin.cdf(1) != 1. || coin.quantile(.75) != 0. ||
		    coin.quantile(std::nextafter(.75, 1.)) != 1. || coin.log_pmf(2).value != -inf)
			return false;
		for (auto p : {0., 1.})
		{
			const auto sure = *Bernoulli::make(domain, p);
			if (sure.quantile(0) != p || sure.quantile(1) != p || sure.log_pmf(p == 0).value != -inf ||
			    sure.sample({}, {}).value != static_cast<std::uint64_t>(p))
				return false;
		}
		for (unsigned i = 0; i < 512; ++i)
		{
			const sampling::Address at{i};
			const auto a = law.sample({}, at);
			const auto b = uniform.sample({}, at);
			const auto c = coin.sample({}, at);
			if (!b || b->value >= 7 || b->weight.value() != 1. / 7 || a.value <= -1 || a.value >= 3 ||
			    a.weight.support() != domain || c.weight.value() != (c.value ? .25 : .75))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
