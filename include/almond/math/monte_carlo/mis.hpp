#pragma once
#include <array>

#include "almond/math/monte_carlo/importance.hpp"

namespace almond::math::monte_carlo
{
	enum class Heuristic
	{
		balance,
		power_two
	};
	template <std::size_t N>
	using FixedCounts = std::array<std::uint32_t, N>;
	template <std::size_t N>
	using ChoiceProbabilities = std::array<double, N>;

	/// All probabilities describe the same event in the same measure. For atoms, use counting mass.
	template <probability::Measure M, std::size_t N, class A>
	requires(N > 0 && (std::same_as<A, double> || std::same_as<A, std::uint32_t>))
	[[nodiscard]] auto mis_weights(const std::array<probability::Weight<M>, N>& proposals,
	                               const std::array<A, N>& allocation, Heuristic mode) noexcept
		-> std::expected<std::array<double, N>, Error>
	{
		double total = 0;
		std::array<double, N> result{};
		std::array<int, N> exponents{};
		std::optional<probability::Support> support;
		int peak = std::numeric_limits<int>::min();
		for (std::size_t i = 0; i < N; ++i)
		{
			const double a = allocation[i];
			if (a == 0)
				continue;
			if (!std::isfinite(a) || a < 0)
				return std::unexpected(Error::invalid_design);
			total += a;
			const auto& p = proposals[i];
			if (!p.valid())
				return std::unexpected(Error::invalid_probability);
			if (support && *support != p.support())
				return std::unexpected(Error::incompatible);
			support = p.support();
			if (p.value() == 0)
				continue;
			// Retain the exponent separately so n*p and its square need never be representable.
			int left, right;
			result[i] = std::frexp(a, &left) * std::frexp(p.value(), &right);
			exponents[i] = left + right;
			peak = std::max(peak, exponents[i]);
		}
		if constexpr (std::same_as<A, double>)
			if (std::abs(total - 1) > 4 * N * std::numeric_limits<double>::epsilon())
				return std::unexpected(Error::invalid_design);
		if (peak == std::numeric_limits<int>::min())
			return std::unexpected(Error::missing_support);
		double sum = 0;
		for (std::size_t i = 0; i < N; ++i)
		{
			if (result[i] == 0)
				continue;
			double t = std::scalbn(result[i], exponents[i] - peak);
			result[i] = mode == Heuristic::balance ? t : t * t;
			sum += result[i];
		}
		for (auto& x : result)
			x /= sum;
		return result;
	}

	/// Sum over all fixed-count draws. For a single random proposal, average over repetitions.
	template <probability::Measure M, std::size_t N, class A>
	[[nodiscard]] auto mis_contribution(double value, std::size_t selected,
	                                    const std::array<probability::Weight<M>, N>& p,
	                                    const std::array<A, N>& allocation, Heuristic mode) noexcept
		-> std::expected<double, Error>
	{
		if (selected >= N || allocation[selected] == 0)
			return std::unexpected(Error::invalid_design);
		auto weights = mis_weights(p, allocation, mode);
		if (!weights)
			return std::unexpected(weights.error());
		if (p[selected].value() == 0)
			return std::unexpected(Error::invalid_probability);
		const auto result = value * (*weights)[selected] / p[selected].value() / allocation[selected];
		if (!std::isfinite(result))
			return std::unexpected(Error::non_finite);
		return result;
	}
} // namespace almond::math::monte_carlo
