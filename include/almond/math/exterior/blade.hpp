#pragma once

#include <array>
#include <cmath>
#include <expected>
#include <limits>

#include "almond/math/exterior/map.hpp"

namespace almond::math::exterior
{
	/// A nonzero decomposable k-vector. The signed scale carries the orientation of its orthonormal factors.
	template <CoordinateSpace V, std::size_t K, detail::SupportedCoefficient T>
	requires(K <= space_traits<V>::dimension)
	class Blade
	{
	public:
		using Value = KVector<V, K, T>;
		using Factors = std::array<Element<V, T>, K>;
		static constexpr auto n = space_traits<V>::dimension;
		[[nodiscard]] auto factors() const noexcept -> const Factors&
		{
			return factors_;
		}
		[[nodiscard]] auto scale() const noexcept -> T
		{
			return scale_;
		}
		[[nodiscard]] auto expand() const noexcept -> Value
		{
			return unit_wedge(factors_) * scale_;
		}

		[[nodiscard]] static auto make(const Value& value, linalg::RankTolerance<T> tolerance = {}) noexcept
			-> std::expected<Blade, NumericError>
		{
			if (!linalg::factorization::finite(value))
				return std::unexpected(NumericError::non_finite);
			if (tolerance.absolute < 0 || tolerance.relative < 0 || !std::isfinite(tolerance.absolute) ||
			    !std::isfinite(tolerance.relative))
				return std::unexpected(NumericError::invalid_argument);
			std::size_t pivot = 0;
			for (std::size_t i = 1; i < PowerSpace<V, K>::size; ++i)
				if (std::abs(basis::component(value, i)) > std::abs(basis::component(value, pivot)))
					pivot = i;
			const auto magnitude = std::abs(basis::component(value, pivot));
			if (magnitude <= tolerance.absolute)
				return std::unexpected(NumericError::degenerate);
			Factors factors{};
			if constexpr (K > 0 && K < n)
			{
				// The orthogonal complement of the row space is exactly ker(x -> x wedge B).
				linalg::LinearMap<V, PowerSpace<V, K + 1>, T> map;
				const auto normalized = value / magnitude;
				for (std::size_t j = 0; j < n; ++j)
					linalg::set_column(map, j, wedge(*basis_element<V, 1, T>(j), normalized));
				const auto decomposition = linalg::qr<linalg::QRSize::full>(linalg::transpose(map));
				if (!decomposition)
					return std::unexpected(decomposition.error());
				const auto rank =
					linalg::numerical_rank(*decomposition, {tolerance.absolute / magnitude, tolerance.relative});
				if (!rank)
					return std::unexpected(rank.error());
				if (rank->count != n - K)
					return std::unexpected(NumericError::invalid_argument);
				for (std::size_t j = 0; j < K; ++j)
					factors.at(j) = linalg::column(decomposition->q, n - K + j);
			}
			else if constexpr (K == n)
			{
				for (std::size_t j = 0; j < K; ++j)
					detail::coordinate(factors.at(j), j) = 1;
			}
			const auto unit = unit_wedge(factors);
			const auto divisor = basis::component(unit, pivot);
			if (divisor == 0)
				return std::unexpected(NumericError::ill_conditioned);
			const auto scale = basis::component(value, pivot) / divisor;
			if (!std::isfinite(scale))
				return std::unexpected(NumericError::out_of_range);
			const auto relative = std::max(tolerance.relative, tolerance.absolute / magnitude);
			for (std::size_t i = 0; i < PowerSpace<V, K>::size; ++i)
			{
				const auto error = std::abs(basis::component(value, i) - scale * basis::component(unit, i));
				if (!std::isfinite(error) || error / magnitude > relative)
					return std::unexpected(NumericError::ill_conditioned);
			}
			return Blade{factors, scale};
		}

	private:
		Blade(Factors factors, T scale) noexcept : factors_(factors), scale_(scale) {}
		static auto unit_wedge(const Factors& factors) noexcept -> Value
		{
			if constexpr (K == 0)
				return *basis_element<V, 0, T>(0);
			else
			{
				linalg::LinearMap<VectorSpace<K>, V, T> columns;
				Index<K> word{};
				for (std::size_t j = 0; j < K; ++j)
				{
					linalg::set_column(columns, j, factors.at(j));
					word.at(j) = j;
				}
				return basis::column_wedge(columns, word);
			}
		}
		Factors factors_;
		T scale_;
	};
} // namespace almond::math::exterior
