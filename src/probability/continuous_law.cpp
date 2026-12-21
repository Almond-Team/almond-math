#include <numbers>

#include "almond/math/probability/continuous_law.hpp"

namespace almond::math::probability
{
	namespace
	{
		constexpr double infinity = std::numeric_limits<double>::infinity();
		auto finite_result(double x) noexcept -> ScalarResult
		{
			if (!std::isfinite(x))
				return std::unexpected(NumericError::out_of_range);
			return x;
		}
		auto normal_tail(double z) noexcept -> double
		{
			return .5 * std::erfc(z / std::numbers::sqrt2);
		}
	} // namespace

	auto ContinuousLaw::normal(Support domain, double mean, double sigma) noexcept
		-> std::expected<ContinuousLaw, NumericError>
	{
		if (!std::isfinite(mean) || !std::isfinite(sigma))
			return std::unexpected(NumericError::non_finite);
		if (sigma <= 0)
			return std::unexpected(NumericError::invalid_argument);
		return ContinuousLaw{domain, Law::normal, mean, sigma};
	}
	auto ContinuousLaw::lognormal(Support domain, double mu, double sigma) noexcept
		-> std::expected<ContinuousLaw, NumericError>
	{
		auto result = normal(domain, mu, sigma);
		if (result)
			result->law_ = Law::lognormal;
		return result;
	}
	auto ContinuousLaw::exponential(Support domain, double rate) noexcept -> std::expected<ContinuousLaw, NumericError>
	{
		if (!(rate > 0 && std::isfinite(rate)))
			return std::unexpected(univariate::invalid(rate));
		return ContinuousLaw{domain, Law::exponential, 0, rate};
	}

	auto ContinuousLaw::log_pdf(double x) const noexcept -> LogWeight<Measure::length>
	{
		if (std::isnan(x))
			return {domain_, x, WeightStatus::invalid};
		if (!std::isfinite(x) || (law_ == Law::lognormal && x <= 0) || (law_ == Law::exponential && x < 0))
			return {domain_, -infinity, WeightStatus::outside};
		if (law_ == Law::exponential)
			return {domain_, std::log(parameter_) - parameter_ * x, WeightStatus::inside};
		const auto y = law_ == Law::normal ? x : std::log(x);
		const auto z = (y - location_) / parameter_;
		const auto log_normal = -.5 * z * z - .5 * std::log(2 * std::numbers::pi) - std::log(parameter_);
		return {domain_, law_ == Law::normal ? log_normal : log_normal - y, WeightStatus::inside};
	}
	auto ContinuousLaw::pdf(double x) const noexcept -> ScalarDensity
	{
		const auto log = log_pdf(x);
		if (log.status == WeightStatus::outside)
			return ScalarDensity::outside(domain_);
		if (log.status != WeightStatus::inside)
			return ScalarDensity::failure(domain_, log.status);
		const auto value = std::exp(log.value);
		if (!std::isfinite(value))
			return ScalarDensity::failure(domain_, WeightStatus::overflow);
		return ScalarDensity::make(domain_, value);
	}
	auto ContinuousLaw::tail(double x, bool upper) const noexcept -> ScalarResult
	{
		if (std::isnan(x))
			return std::unexpected(NumericError::non_finite);
		if (law_ != Law::normal && x <= 0)
			return upper ? 1. : 0.;
		if (law_ == Law::exponential)
			return upper ? std::exp(-parameter_ * x) : -std::expm1(-parameter_ * x);
		const auto z = ((law_ == Law::normal ? x : std::log(x)) - location_) / parameter_;
		return normal_tail(upper ? z : -z);
	}
	auto ContinuousLaw::from_normal(double z) const noexcept -> ScalarResult
	{
		const auto value = std::fma(parameter_, z, location_);
		if (law_ == Law::normal)
			return finite_result(value);
		const auto x = std::exp(value);
		if (x == 0)
			return std::unexpected(NumericError::out_of_range);
		return finite_result(x);
	}
	auto ContinuousLaw::quantile(double p) const noexcept -> ScalarResult
	{
		if (!univariate::valid_probability(p))
			return std::unexpected(univariate::invalid(p));
		if (p == 0)
			return law_ == Law::normal ? -infinity : 0.;
		if (p == 1)
			return infinity;
		if (law_ == Law::exponential)
			return finite_result(-std::log1p(-p) / parameter_);
		if (p == .5)
			return from_normal(0);
		const auto tail_p = std::min(p, 1 - p);
		double lo = 0, hi = 40;
		for (unsigned i = 0; i < 128; ++i)
		{
			const auto mid = std::midpoint(lo, hi);
			if (mid == lo || mid == hi)
				break;
			if (normal_tail(mid) > tail_p)
				lo = mid;
			else
				hi = mid;
		}
		return from_normal(p < .5 ? -hi : hi);
	}
	auto ContinuousLaw::transform(double u, double v) const noexcept -> ScalarResult
	{
		if (!(u > 0 && u < 1))
			return std::unexpected(univariate::invalid(u));
		if (law_ == Law::exponential)
			return finite_result(-std::log(u) / parameter_);
		if (!(v >= 0 && v < 1))
			return std::unexpected(univariate::invalid(v));
		return from_normal(std::sqrt(-2 * std::log(u)) * std::cos(2 * std::numbers::pi * v));
	}
	auto ContinuousLaw::sample(sampling::Stream key, sampling::Address at) const noexcept
		-> std::expected<ScalarSample, NumericError>
	{
		const auto u = sampling::open_unit_interval(sampling::philox_word(key, at));
		double v = 0;
		if (law_ != Law::exponential)
		{
			if (!sampling::contains_range(at.dimension, 2))
				return std::unexpected(NumericError::out_of_range);
			++at.dimension;
			v = sampling::open_unit_interval(sampling::philox_word(key, at));
		}
		const auto x = transform(u, v);
		if (!x)
			return std::unexpected(x.error());
		const auto weight = pdf(*x);
		if (!weight.valid())
			return std::unexpected(NumericError::out_of_range);
		return ScalarSample{*x, weight};
	}
} // namespace almond::math::probability
