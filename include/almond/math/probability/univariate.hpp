#pragma once

#include <algorithm>
#include <expected>
#include <numeric>

#include "almond/math/probability/measure.hpp"
#include "almond/math/sampling/philox.hpp"

namespace almond::math::probability
{
	using ScalarResult = std::expected<double, NumericError>;
	using ScalarDensity = Density<Measure::length>;
	using ScalarSample = Sample<double, Measure::length>;
	using CountSample = Sample<std::uint64_t, Measure::counting>;

	namespace univariate
	{
		constexpr auto valid_probability(double p) noexcept -> bool
		{
			return p >= 0 && p <= 1;
		}
		constexpr auto invalid(double p) noexcept -> NumericError
		{
			return std::isfinite(p) ? NumericError::invalid_argument : NumericError::non_finite;
		}
		inline auto draw_error(sampling::DrawError e) noexcept -> NumericError
		{
			if (e == sampling::DrawError::exhausted)
				return NumericError::no_convergence;
			if (e == sampling::DrawError::range_overflow)
				return NumericError::out_of_range;
			return NumericError::invalid_argument;
		}
		inline auto open_parameter(sampling::Stream key, sampling::Address at) noexcept -> double
		{
			return (double(sampling::philox_word(key, at)) + .5) * 0x1p-32;
		}
	} // namespace univariate

	class Uniform
	{
	public:
		[[nodiscard]] static auto make(Support domain, double low, double high) noexcept
			-> std::expected<Uniform, NumericError>
		{
			if (!std::isfinite(low) || !std::isfinite(high))
				return std::unexpected(NumericError::non_finite);
			if (!(low < high))
				return std::unexpected(NumericError::invalid_argument);
			if (!std::isfinite(high - low) || !std::isfinite(1 / (high - low)))
				return std::unexpected(NumericError::out_of_range);
			return Uniform{domain, low, high};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pdf(double x) const noexcept -> ScalarDensity
		{
			if (std::isnan(x))
				return ScalarDensity::failure(domain_, WeightStatus::invalid);
			if (x < low_ || x > high_)
				return ScalarDensity::outside(domain_);
			return ScalarDensity::make(domain_, 1 / (high_ - low_));
		}
		[[nodiscard]] auto log_pdf(double x) const noexcept -> LogWeight<Measure::length>
		{
			return log_weight(pdf(x));
		}
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			if (std::isnan(x))
				return std::unexpected(NumericError::non_finite);
			if (x <= low_)
				return 0.;
			if (x >= high_)
				return 1.;
			return (x - low_) / (high_ - low_);
		}
		[[nodiscard]] auto quantile(double p) const noexcept -> ScalarResult
		{
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			return std::lerp(low_, high_, p);
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const noexcept -> ScalarSample
		{
			const auto x = std::lerp(low_, high_, univariate::open_parameter(key, at));
			return {x, pdf(x)};
		}

	private:
		Uniform(Support domain, double low, double high) : domain_(domain), low_(low), high_(high) {}
		Support domain_;
		double low_, high_;
	};

	// Uniform over integer IDs [0,count).
	class DiscreteUniform
	{
	public:
		[[nodiscard]] static auto make(Support domain, sampling::Word count) noexcept
			-> std::expected<DiscreteUniform, NumericError>
		{
			if (!count)
				return std::unexpected(NumericError::invalid_argument);
			return DiscreteUniform{domain, count};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pmf(std::int64_t x) const noexcept -> Mass<>
		{
			return x >= 0 && x < count_ ? Mass<>::make(domain_, 1. / count_) : Mass<>::outside(domain_);
		}
		[[nodiscard]] auto log_pmf(std::int64_t x) const noexcept -> LogWeight<Measure::counting>
		{
			return log_weight(pmf(x));
		}
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			if (std::isnan(x))
				return std::unexpected(NumericError::non_finite);
			if (x < 0)
				return 0.;
			if (x >= count_ - 1)
				return 1.;
			return (std::floor(x) + 1) / count_;
		}
		[[nodiscard]] auto quantile(double p) const noexcept -> ScalarResult
		{
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			auto i = std::max(0., std::ceil(p * count_) - 1);
			// Correct a product rounded onto or just beyond a CDF jump.
			if (i > 0 && i / count_ >= p)
				--i;
			if ((i + 1) / count_ < p)
				++i;
			return i;
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at, sampling::Word budget = 64) const noexcept
			-> std::expected<CountSample, NumericError>
		{
			auto result = sampling::uniform_below(key, at, count_, budget);
			if (!result)
				return std::unexpected(univariate::draw_error(result.error()));
			return CountSample{result->value, pmf(result->value)};
		}

	private:
		DiscreteUniform(Support domain, sampling::Word count) : domain_(domain), count_(count) {}
		Support domain_;
		sampling::Word count_;
	};

	class Bernoulli
	{
	public:
		[[nodiscard]] static auto make(Support domain, double p) noexcept -> std::expected<Bernoulli, NumericError>
		{
			if (!univariate::valid_probability(p))
				return std::unexpected(univariate::invalid(p));
			return Bernoulli{domain, p};
		}
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pmf(std::int64_t x) const noexcept -> Mass<>
		{
			if (x == 0 && p_ < 1)
				return Mass<>::make(domain_, 1 - p_);
			if (x == 1 && p_ > 0)
				return Mass<>::make(domain_, p_);
			return Mass<>::outside(domain_);
		}
		[[nodiscard]] auto log_pmf(std::int64_t x) const noexcept -> LogWeight<Measure::counting>
		{
			if (x == 0 && p_ < 1)
				return {domain_, std::log1p(-p_), WeightStatus::inside};
			return log_weight(pmf(x));
		}
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			if (std::isnan(x))
				return std::unexpected(NumericError::non_finite);
			if (x < 0)
				return 0.;
			return x < 1 ? 1 - p_ : 1.;
		}
		[[nodiscard]] auto quantile(double q) const noexcept -> ScalarResult
		{
			if (!univariate::valid_probability(q))
				return std::unexpected(univariate::invalid(q));
			return p_ == 1 || (q == 1 && p_ > 0) || q > 1 - p_ ? 1. : 0.;
		}
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const noexcept -> CountSample
		{
			const bool one = univariate::open_parameter(key, at) < p_;
			return {one, pmf(one)};
		}

	private:
		Bernoulli(Support domain, double p) : domain_(domain), p_(p) {}
		Support domain_;
		double p_;
	};
} // namespace almond::math::probability
