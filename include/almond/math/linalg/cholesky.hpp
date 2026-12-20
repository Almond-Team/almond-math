#pragma once

#include <cmath>
#include <expected>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/matrix_ops.hpp"

namespace almond::math::linalg
{
	/// A = LL^T. solve_transposed_lower() also constructs orthonormal metric directions.
	template <CoordinateSpace Space, detail::SupportedCoefficient T>
	struct Cholesky
	{
		LinearMap<Space, Space, T> lower;
		static constexpr auto n = space_traits<Space>::dimension;

		[[nodiscard]] auto solve_transposed_lower(Element<Space, T> x) const noexcept
			-> std::expected<Element<Space, T>, NumericError>
		{
			for (auto end = n; end > 0; --end)
			{
				const auto i = end - 1;
				auto& current = detail::coordinate(x, i);
				if (!std::isfinite(current))
					return std::unexpected(NumericError::non_finite);
				for (auto j = i + 1; j < n; ++j)
					current -= lower(j, i) * detail::coordinate(x, j);
				current /= lower(i, i);
				if (!std::isfinite(current))
					return std::unexpected(NumericError::ill_conditioned);
			}
			return x;
		}

		[[nodiscard]] auto solve(Element<Space, T> x) const noexcept -> std::expected<Element<Space, T>, NumericError>
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				auto& current = detail::coordinate(x, i);
				if (!std::isfinite(current))
					return std::unexpected(NumericError::non_finite);
				for (std::size_t j = 0; j < i; ++j)
					current -= lower(i, j) * detail::coordinate(x, j);
				current /= lower(i, i);
				if (!std::isfinite(current))
					return std::unexpected(NumericError::ill_conditioned);
			}
			return solve_transposed_lower(x);
		}
		template <CoordinateSpace RHS>
		[[nodiscard]] auto solve(const LinearMap<RHS, Space, T>& rhs) const noexcept
			-> std::expected<LinearMap<RHS, Space, T>, NumericError>
		{
			LinearMap<RHS, Space, T> result;
			for (std::size_t i = 0; i < space_traits<RHS>::dimension; ++i)
			{
				const auto solution = solve(column(rhs, i));
				if (!solution)
					return std::unexpected(solution.error());
				set_column(result, i, *solution);
			}
			return result;
		}
	};

	template <CoordinateSpace Space, detail::SupportedCoefficient T>
	[[nodiscard]] auto cholesky(const LinearMap<Space, Space, T>& matrix) noexcept
		-> std::expected<Cholesky<Space, T>, NumericError>
	{
		Cholesky<Space, T> result;
		auto& lower = result.lower;
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			for (std::size_t j = 0; j <= i; ++j)
			{
				T value = matrix(i, j);
				if (!std::isfinite(value) || !std::isfinite(matrix(j, i)))
					return std::unexpected(NumericError::non_finite);
				if (value != matrix(j, i))
					return std::unexpected(NumericError::invalid_argument);
				for (std::size_t k = 0; k < j; ++k)
					value -= lower(i, k) * lower(j, k);
				if (!std::isfinite(value))
					return std::unexpected(NumericError::out_of_range);
				if (i == j)
				{
					if (!(value > 0))
						return std::unexpected(NumericError::degenerate);
					lower(i, j) = std::sqrt(value);
				}
				else
				{
					lower(i, j) = value / lower(j, j);
					if (!std::isfinite(lower(i, j)))
						return std::unexpected(NumericError::ill_conditioned);
				}
			}
		}
		return result;
	}
} // namespace almond::math::linalg
