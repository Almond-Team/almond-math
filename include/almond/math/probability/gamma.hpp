#pragma once

#include <span>

#include "almond/math/probability/univariate.hpp"

namespace almond::math::probability
{
	namespace univariate
	{
		[[nodiscard]] auto log_gamma_draw(double shape, sampling::Stream key, sampling::Address at,
		                                  sampling::Word budget) noexcept -> ScalarResult;
		[[nodiscard]] auto gamma_tail(double shape, double x, bool upper) noexcept -> ScalarResult;
		[[nodiscard]] auto beta_tail(double a, double b, double x, bool upper) noexcept -> ScalarResult;
	} // namespace univariate

	class Gamma
	{
	public:
		[[nodiscard]] static auto make(Support domain, double shape, double scale) noexcept
			-> std::expected<Gamma, NumericError>;
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pdf(double x) const noexcept -> ScalarDensity;
		[[nodiscard]] auto log_pdf(double x) const noexcept -> LogWeight<Measure::length>;
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			return univariate::gamma_tail(shape_, x / scale_, false);
		}
		[[nodiscard]] auto survival(double x) const noexcept -> ScalarResult
		{
			return univariate::gamma_tail(shape_, x / scale_, true);
		}
		[[nodiscard]] auto quantile(double probability) const noexcept -> ScalarResult;
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at, sampling::Word budget = 64) const noexcept
			-> std::expected<ScalarSample, NumericError>;

	private:
		Gamma(Support domain, double shape, double scale) : domain_(domain), shape_(shape), scale_(scale) {}
		Support domain_;
		double shape_, scale_;
	};

	class Beta
	{
	public:
		[[nodiscard]] static auto make(Support domain, double a, double b) noexcept
			-> std::expected<Beta, NumericError>;
		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pdf(double x) const noexcept -> ScalarDensity;
		[[nodiscard]] auto log_pdf(double x) const noexcept -> LogWeight<Measure::length>;
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			return univariate::beta_tail(a_, b_, x, false);
		}
		[[nodiscard]] auto survival(double x) const noexcept -> ScalarResult
		{
			return univariate::beta_tail(a_, b_, x, true);
		}
		[[nodiscard]] auto quantile(double probability) const noexcept -> ScalarResult;
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at, sampling::Word budget = 64) const noexcept
			-> std::expected<ScalarSample, NumericError>;

	private:
		Beta(Support domain, double a, double b) : domain_(domain), a_(a), b_(b) {}
		Support domain_;
		double a_, b_;
	};
} // namespace almond::math::probability
