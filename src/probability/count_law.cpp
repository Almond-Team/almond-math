#include "almond/math/probability/count_law.hpp"

namespace almond::math::probability
{
	namespace
	{
		constexpr double infinity = std::numeric_limits<double>::infinity();
		constexpr std::int64_t largest_exact = (std::int64_t{1} << 53) - 1;
		constexpr double log_tau = 1.83787706640934548356;

		// The small remainder in log(k!) after removing Stirling's leading terms.
		auto correction(double k) noexcept -> double
		{
			if (k < 16)
				return std::lgamma(k + 1) - (k + .5) * std::log(k) + k - .5 * log_tau;
			const auto v = 1 / (k * k);
			return (1. / 12 - v * (1. / 360 - v * (1. / 1260 - v * (1. / 1680 - v / 1188)))) / k;
		}
		// k*log(k/mean)+mean-k without cancellation near the mode.
		auto deviance(double k, double mean) noexcept -> double
		{
			if (std::abs(k - mean) > .125 * (k + mean))
				return k * (std::log(k) - std::log(mean)) + (mean - k);
			const auto v = (k - mean) / (k + mean);
			double result = (k - mean) * v;
			double power = 2 * k * v;
			for (int j = 3; j <= 21; j += 2)
			{
				power *= v * v;
				result += power / j;
			}
			return result;
		}
	} // namespace

	auto CountLaw::binomial(Support domain, std::uint32_t n, double p) noexcept -> std::expected<CountLaw, NumericError>
	{
		if (!univariate::valid_probability(p))
			return std::unexpected(univariate::invalid(p));
		return CountLaw{domain, Law::binomial, p, n};
	}
	auto CountLaw::geometric(Support domain, double p) noexcept -> std::expected<CountLaw, NumericError>
	{
		if (!univariate::valid_probability(p) || p == 0)
			return std::unexpected(univariate::invalid(p));
		return CountLaw{domain, Law::geometric, p};
	}
	auto CountLaw::poisson(Support domain, double rate) noexcept -> std::expected<CountLaw, NumericError>
	{
		if (!std::isfinite(rate) || rate < 0)
			return std::unexpected(univariate::invalid(rate));
		return CountLaw{domain, Law::poisson, rate};
	}
	auto CountLaw::degenerate() const noexcept -> bool
	{
		return parameter_ == 0 || (law_ != Law::poisson && parameter_ == 1) || (law_ == Law::binomial && !trials_);
	}
	auto CountLaw::first() const noexcept -> std::uint32_t
	{
		return law_ == Law::binomial && parameter_ == 1 ? trials_ : 0u;
	}
	auto CountLaw::log_pmf(std::int64_t x) const noexcept -> LogWeight<Measure::counting>
	{
		if (x < first() || (degenerate() && x != first()) || (law_ == Law::binomial && x > trials_))
			return {domain_, -infinity, WeightStatus::outside};
		if (degenerate())
			return {domain_, 0, WeightStatus::inside};
		const auto k = static_cast<double>(x), p = parameter_;
		double value{};
		if (law_ == Law::geometric)
			value = std::log(p) + k * std::log1p(-p);
		else if (law_ == Law::poisson)
			value = x == 0 ? -p : -deviance(k, p) - .5 * (log_tau + std::log(k)) - correction(k);
		else
		{
			const double n = trials_, other = n - k;
			if (x == 0)
				value = n * std::log1p(-p);
			else if (x == trials_)
				value = n * std::log(p);
			else
				value = correction(n) - correction(k) - correction(other) - deviance(k, n * p) -
				        deviance(other, n * (1 - p)) - .5 * (log_tau + std::log(k * other / n));
		}
		return {domain_, value, WeightStatus::inside};
	}
	auto CountLaw::pmf(std::int64_t x) const noexcept -> Mass<>
	{
		const auto log = log_pmf(x);
		return log.status == WeightStatus::outside ? Mass<>::outside(domain_) :
		                                             Mass<>::make(domain_, std::exp(log.value));
	}

	auto CountLaw::tail(double x, bool upper) const noexcept -> ScalarResult
	{
		if (std::isnan(x))
			return std::unexpected(NumericError::non_finite);
		if (x < first())
			return upper ? 1. : 0.;
		if (degenerate() || x == infinity || (law_ == Law::binomial && x >= trials_))
			return upper ? 0. : 1.;
		x = std::floor(x);
		if (law_ == Law::geometric)
		{
			const auto log = (x + 1) * std::log1p(-parameter_);
			return upper ? std::exp(log) : -std::expm1(log);
		}
		if (x > largest_exact)
			return std::unexpected(NumericError::out_of_range);
		// Sum outwards from the query on the decreasing side. Form the opposite tail only once.
		const bool bin = law_ == Law::binomial;
		const double p = parameter_;
		if (bin && p == .5 && 2 * x + 1 == trials_)
			return .5;
		const bool right = x >= (bin ? trials_ * p : p);
		auto k = static_cast<std::int64_t>(x) + (right ? 1 : 0);
		const auto log = log_pmf(k).value;
		double sum = 1, term = 1;
		for (unsigned iteration = 0; iteration < 1000000; ++iteration)
		{
			const auto j = static_cast<double>(k);
			if (right)
			{
				term *= bin ? ((trials_ - j) / (j + 1)) * (p / (1 - p)) : p / (j + 1);
				++k;
			}
			else
			{
				term *= bin ? (j / (trials_ - j + 1) * (1 - p)) / p : j / p;
				--k;
			}
			sum += term;
			if (term <= std::numeric_limits<double>::epsilon() * sum)
			{
				const auto ln = std::min(log + std::log(sum), 0.);
				return upper == right ? std::exp(ln) : -std::expm1(ln);
			}
		}
		return std::unexpected(NumericError::no_convergence);
	}

	auto CountLaw::quantile(double q) const noexcept -> ScalarResult
	{
		if (!univariate::valid_probability(q))
			return std::unexpected(univariate::invalid(q));
		if (degenerate() || q == 0)
			return static_cast<double>(first());
		if (q == 1)
			return law_ == Law::binomial ? double(trials_) : infinity;
		if (law_ == Law::geometric)
		{
			const auto n = std::log1p(-q) / std::log1p(-parameter_);
			if (n > largest_exact)
				return std::unexpected(NumericError::out_of_range);
			auto k = std::max(0., std::ceil(n) - 1);
			if (*cdf(k) < q)
				++k;
			if (k > 0 && *cdf(k - 1) >= q)
				--k;
			return k;
		}
		std::int64_t lo = 0, hi = law_ == Law::binomial ? trials_ : 1;
		while (law_ == Law::poisson)
		{
			const auto f = cdf(static_cast<double>(hi));
			if (!f)
				return std::unexpected(f.error());
			if (*f >= q)
				break;
			if (hi == largest_exact)
				return std::unexpected(NumericError::out_of_range);
			hi = std::min(hi * 2, largest_exact);
		}
		while (lo < hi)
		{
			const auto middle = std::midpoint(lo, hi);
			const auto f = cdf(static_cast<double>(middle));
			if (!f)
				return std::unexpected(f.error());
			if (*f < q)
				lo = middle + 1;
			else
				hi = middle;
		}
		return static_cast<double>(lo);
	}
	auto CountLaw::sample(sampling::Stream key, sampling::Address at) const noexcept
		-> std::expected<CountSample, NumericError>
	{
		auto x = quantile(univariate::open_parameter(key, at));
		if (!x)
			return std::unexpected(x.error());
		return CountSample{static_cast<std::uint64_t>(*x), pmf(static_cast<std::int64_t>(*x))};
	}
} // namespace almond::math::probability
