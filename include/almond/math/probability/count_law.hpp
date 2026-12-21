#pragma once

#include "almond/math/probability/univariate.hpp"

namespace almond::math::probability
{
	/// Non-negative counts. Geometric counts failures before the first success.
	class CountLaw
	{
	public:
		[[nodiscard]] static auto binomial(Support domain, std::uint32_t trials, double probability) noexcept
			-> std::expected<CountLaw, NumericError>;
		[[nodiscard]] static auto geometric(Support domain, double probability) noexcept
			-> std::expected<CountLaw, NumericError>;
		[[nodiscard]] static auto poisson(Support domain, double rate) noexcept
			-> std::expected<CountLaw, NumericError>;

		[[nodiscard]] auto support() const noexcept -> Support
		{
			return domain_;
		}
		[[nodiscard]] auto pmf(std::int64_t x) const noexcept -> Mass<>;
		[[nodiscard]] auto log_pmf(std::int64_t x) const noexcept -> LogWeight<Measure::counting>;
		[[nodiscard]] auto cdf(double x) const noexcept -> ScalarResult
		{
			return tail(x, false);
		}
		[[nodiscard]] auto survival(double x) const noexcept -> ScalarResult
		{
			return tail(x, true);
		}
		[[nodiscard]] auto quantile(double probability) const noexcept -> ScalarResult;
		[[nodiscard]] auto sample(sampling::Stream key, sampling::Address at) const noexcept
			-> std::expected<CountSample, NumericError>;

	private:
		enum class Law
		{
			binomial,
			geometric,
			poisson
		};
		CountLaw(Support domain, Law law, double parameter, std::uint32_t trials = 0)
			: domain_(domain), law_(law), parameter_(parameter), trials_(trials)
		{}
		[[nodiscard]] auto tail(double x, bool upper) const noexcept -> ScalarResult;
		[[nodiscard]] auto degenerate() const noexcept -> bool;
		[[nodiscard]] auto first() const noexcept -> std::uint32_t;
		Support domain_;
		Law law_;
		double parameter_;
		std::uint32_t trials_;
	};
} // namespace almond::math::probability
