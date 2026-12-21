#pragma once

#include "almond/math/probability/univariate.hpp"

namespace almond::math::probability
{
	class ContinuousLaw
	{
	public:
		[[nodiscard]] static auto normal(Support domain, double mean, double sigma) noexcept
			-> std::expected<ContinuousLaw, NumericError>;
		/// mu and sigma describe log(X).
		[[nodiscard]] static auto lognormal(Support domain, double mu, double sigma) noexcept
			-> std::expected<ContinuousLaw, NumericError>;
		[[nodiscard]] static auto exponential(Support domain, double rate) noexcept
			-> std::expected<ContinuousLaw, NumericError>;

		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pdf(double x) const noexcept -> ScalarDensity;
		[[nodiscard]] auto log_pdf(double x) const noexcept -> LogWeight<Measure::length>;
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			return tail(x, false);
		}
		[[nodiscard]] auto survival(double x) const noexcept -> ScalarResult
		{
			return tail(x, true);
		}
		[[nodiscard]] auto quantile(double probability) const noexcept -> ScalarResult;
		[[nodiscard]] auto transform(double u, double v = 0) const noexcept -> ScalarResult;
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const noexcept
			-> std::expected<ScalarSample, NumericError>;

	private:
		enum class Law
		{
			normal,
			lognormal,
			exponential
		};
		ContinuousLaw(Support domain, Law law, double location, double parameter)
			: domain_(domain), law_(law), location_(location), parameter_(parameter)
		{}
		[[nodiscard]] auto tail(double x, bool upper) const noexcept -> ScalarResult;
		[[nodiscard]] auto from_normal(double z) const noexcept -> ScalarResult;
		Support domain_;
		Law law_;
		double location_, parameter_;
	};
} // namespace almond::math::probability
