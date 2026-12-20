#pragma once

#include "almond/math/exterior/contraction.hpp"
#include "almond/math/spaces/orientation.hpp"

namespace almond::math::exterior
{
	/// Poincare duality with the chosen volume form, independent of the metric.
	template <typename V, std::size_t K, ExteriorCoefficient T>
	[[nodiscard]] constexpr auto complement(const KVector<V, K, T>& x,
	                                        Orientation orientation = Orientation::positive) noexcept
	{
		constexpr auto count = PowerSpace<V, K>::size;
		Form<V, space_traits<V>::dimension - K, T> result;
		for (std::size_t i = 0; i < count; ++i)
		{
			const auto indices = *axes<V, K>(i);
			bool negative = orientation == Orientation::negative;
			for (std::size_t j = 0; j < K; ++j)
				if ((indices.at(j) - j) % 2)
					negative = !negative;
			const auto& value = basis::component(x, i);
			basis::component(result, count - 1 - i) = negative ? -value : value;
		}
		return result;
	}

	template <typename V, std::size_t K, ExteriorCoefficient T>
	[[nodiscard]] constexpr auto inverse_complement(const KVector<V, K, T>& x,
	                                                Orientation orientation = Orientation::positive) noexcept
	{
		const auto result = complement(x, orientation);
		if constexpr (K % 2 && (space_traits<V>::dimension - K) % 2)
			return -result;
		else
			return result;
	}

	/// On forms, alpha wedge star(beta) is their induced pairing times the oriented volume form.
	template <typename V, std::size_t K, detail::SupportedCoefficient T>
	[[nodiscard]] auto hodge_star(const linalg::Metric<V, T>& metric, const Form<V, K, T>& x,
	                              Orientation orientation = Orientation::positive) noexcept
		-> std::expected<Form<V, space_traits<V>::dimension - K, T>, NumericError>
	{
		if (!linalg::factorization::finite(x))
			return std::unexpected(NumericError::non_finite);
		const auto density = metric.volume_density();
		if (!density)
			return std::unexpected(density.error());
		const auto inverse = metric.inverse();
		if (!inverse)
			return std::unexpected(inverse.error());
		auto result = complement(basis::image(*inverse, x), orientation) * (*density);
		if (!linalg::factorization::finite(result))
			return std::unexpected(NumericError::out_of_range);
		return result;
	}

	template <typename V, std::size_t K, detail::SupportedCoefficient T>
	[[nodiscard]] auto inverse_hodge_star(const linalg::Metric<V, T>& metric, const Form<V, K, T>& x,
	                                      Orientation orientation = Orientation::positive) noexcept
	{
		auto result = hodge_star(metric, x, orientation);
		const bool parity = K % 2 && (space_traits<V>::dimension - K) % 2;
		if (result && parity != (metric.inertia().negative % 2 != 0))
			*result = -*result;
		return result;
	}
} // namespace almond::math::exterior
