#include <numbers>

#include "almond/math/probability/gamma.hpp"

namespace almond::math::probability
{
	namespace
	{
		constexpr double infinity = std::numeric_limits<double>::infinity();

		auto density(LogWeight<Measure::length> log) noexcept -> ScalarDensity
		{
			if (log.status == WeightStatus::outside)
				return ScalarDensity::outside(log.support);
			if (log.status != WeightStatus::inside)
				return ScalarDensity::failure(log.support, log.status);
			const auto value = std::exp(log.value);
			if (!std::isfinite(value))
				return ScalarDensity::failure(log.support, WeightStatus::overflow);
			return ScalarDensity::make(log.support, value);
		}
		auto endpoint(Support domain, double shape, double limit) noexcept -> LogWeight<Measure::length>
		{
			if (shape < 1)
				return {domain, infinity, WeightStatus::singular};
			return {domain, shape == 1 ? limit : -infinity, WeightStatus::inside};
		}
		template <class Law>
		auto invert(const Law& law, double p, double hi) noexcept -> ScalarResult
		{
			const bool right = p > .5;
			const auto target = right ? 1 - p : p;
			const auto below = [&](double x) -> std::expected<bool, NumericError>
			{
				const auto f = right ? law.survival(x) : law.cdf(x);
				if (!f)
					return std::unexpected(f.error());
				return right ? *f > target : *f < target;
			};
			double lo = 0;
			for (;;)
			{
				if (!std::isfinite(hi))
					return std::unexpected(NumericError::out_of_range);
				const auto advance = below(hi);
				if (!advance)
					return std::unexpected(advance.error());
				if (!*advance)
					break;
				lo = hi;
				hi *= 2;
			}
			for (unsigned k = 0; k < 2200; ++k)
			{
				const auto mid = std::midpoint(lo, hi);
				if (mid == lo || mid == hi)
					return hi;
				const auto advance = below(mid);
				if (!advance)
					return std::unexpected(advance.error());
				if (*advance)
					lo = mid;
				else
					hi = mid;
			}
			return std::unexpected(NumericError::no_convergence);
		}
	} // namespace

	auto univariate::log_gamma_draw(double shape, sampling::Stream key, sampling::Address at,
	                                sampling::Word budget) noexcept -> ScalarResult
	{
		if (!sampling::contains_range(at.retry, budget) || !sampling::contains_range(at.dimension, 4))
			return std::unexpected(NumericError::out_of_range);
		// Marsaglia-Tsang, with a shape boost and an independent uniform below shape one.
		const double d = (shape < 1 ? shape + 1 : shape) - 1. / 3, c = 1 / (3 * std::sqrt(d));
		for (sampling::Word r = 0; r < budget; ++r)
		{
			const auto u = [&](sampling::Word lane)
			{
				return univariate::open_parameter(key, {at.sample, at.step, at.dimension + lane, at.retry + r});
			};
			const auto z = std::sqrt(-2 * std::log(u(0))) * std::cos(2 * std::numbers::pi * u(1));
			const auto delta = c * z;
			if (delta <= -1)
				continue;
			const auto log_v = 3 * std::log1p(delta);
			if (std::log(u(2)) >= .5 * z * z + d * (log_v - std::expm1(log_v)))
				continue;
			const auto value = std::log(d) + log_v + (shape < 1 ? std::log(u(3)) / shape : 0);
			if (!std::isfinite(value))
				return std::unexpected(NumericError::out_of_range);
			return value;
		}
		return std::unexpected(NumericError::no_convergence);
	}

	auto Gamma::make(Support domain, double shape, double scale) noexcept -> std::expected<Gamma, NumericError>
	{
		if (!std::isfinite(shape) || !std::isfinite(scale))
			return std::unexpected(NumericError::non_finite);
		if (shape <= 0 || scale <= 0)
			return std::unexpected(NumericError::invalid_argument);
		if (!std::isfinite(std::lgamma(shape)))
			return std::unexpected(NumericError::out_of_range);
		return Gamma{domain, shape, scale};
	}
	auto Gamma::log_pdf(double x) const noexcept -> LogWeight<Measure::length>
	{
		if (std::isnan(x))
			return {domain_, x, WeightStatus::invalid};
		if (x < 0 || std::isinf(x))
			return {domain_, -infinity, WeightStatus::outside};
		if (x == 0)
			return endpoint(domain_, shape_, -std::log(scale_));
		const auto log_scale = std::log(scale_);
		const auto value = (shape_ - 1) * (std::log(x) - log_scale) - x / scale_ - std::lgamma(shape_) - log_scale;
		return {domain_, value, WeightStatus::inside};
	}
	auto Gamma::pdf(double x) const noexcept -> ScalarDensity
	{
		return density(log_pdf(x));
	}
	auto Gamma::quantile(double p) const noexcept -> ScalarResult
	{
		if (!univariate::valid_probability(p))
			return std::unexpected(univariate::invalid(p));
		if (p == 0 || p == 1)
			return p == 0 ? 0. : infinity;
		return invert(*this, p, std::max(1., shape_) * scale_);
	}
	auto Gamma::sample(sampling::Stream key, sampling::Address at, sampling::Word budget) const noexcept
		-> std::expected<ScalarSample, NumericError>
	{
		const auto log = univariate::log_gamma_draw(shape_, key, at, budget);
		if (!log)
			return std::unexpected(log.error());
		const auto x = std::exp(*log + std::log(scale_));
		if (!std::isfinite(x) || x == 0)
			return std::unexpected(NumericError::out_of_range);
		const auto weight = pdf(x);
		if (!weight.valid())
			return std::unexpected(NumericError::out_of_range);
		return ScalarSample{x, weight};
	}

	auto Beta::make(Support domain, double a, double b) noexcept -> std::expected<Beta, NumericError>
	{
		if (!std::isfinite(a) || !std::isfinite(b))
			return std::unexpected(NumericError::non_finite);
		if (a <= 0 || b <= 0)
			return std::unexpected(NumericError::invalid_argument);
		if (!std::isfinite(std::lgamma(a + b)))
			return std::unexpected(NumericError::out_of_range);
		return Beta{domain, a, b};
	}
	auto Beta::log_pdf(double x) const noexcept -> LogWeight<Measure::length>
	{
		if (std::isnan(x))
			return {domain_, x, WeightStatus::invalid};
		if (x < 0 || x > 1)
			return {domain_, -infinity, WeightStatus::outside};
		if (x == 0)
			return endpoint(domain_, a_, std::log(b_));
		if (x == 1)
			return endpoint(domain_, b_, std::log(a_));
		return {domain_,
		        (a_ - 1) * std::log(x) + (b_ - 1) * std::log1p(-x) + std::lgamma(a_ + b_) - std::lgamma(a_) -
		            std::lgamma(b_),
		        WeightStatus::inside};
	}
	auto Beta::pdf(double x) const noexcept -> ScalarDensity
	{
		return density(log_pdf(x));
	}
	auto Beta::quantile(double p) const noexcept -> ScalarResult
	{
		if (!univariate::valid_probability(p))
			return std::unexpected(univariate::invalid(p));
		if (p == 0 || p == 1)
			return p;
		return invert(*this, p, 1);
	}
	auto Beta::sample(sampling::Stream key, sampling::Address at, sampling::Word budget) const noexcept
		-> std::expected<ScalarSample, NumericError>
	{
		if (!sampling::contains_range(at.dimension, 8))
			return std::unexpected(NumericError::out_of_range);
		auto a = univariate::log_gamma_draw(a_, key, at, budget);
		if (!a)
			return std::unexpected(a.error());
		at.dimension += 4;
		auto b = univariate::log_gamma_draw(b_, key, at, budget);
		if (!b)
			return std::unexpected(b.error());
		const auto ratio = std::exp(-std::abs(*a - *b));
		const auto x = (*a < *b ? ratio : 1) / (1 + ratio);
		if (!(x > 0 && x < 1))
			return std::unexpected(NumericError::out_of_range);
		const auto weight = pdf(x);
		if (!weight.valid())
			return std::unexpected(NumericError::out_of_range);
		return ScalarSample{x, weight};
	}
} // namespace almond::math::probability
