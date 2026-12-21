#pragma once

#include <cmath>
#include <expected>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/matrix_ops.hpp"

namespace almond::math::linalg
{
	namespace cholesky_detail
	{
		template <typename T, class Matrix, class Lower>
		auto factor(std::size_t n, const Matrix& matrix, Lower& lower, T tolerance = T{}) noexcept
			-> std::expected<void, NumericError>
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				for (std::size_t j = 0; j <= i; ++j)
				{
					T value = matrix(i, j);
					if (!std::isfinite(value) || !std::isfinite(matrix(j, i)))
						return std::unexpected(NumericError::non_finite);
					if (std::abs(value - matrix(j, i)) > tolerance)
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
			return {};
		}
		template <typename T, class Lower>
		auto log_determinant(std::size_t n, const Lower& lower) noexcept -> T
		{
			T sum{};
			for (std::size_t i = 0; i < n; ++i)
				sum += std::log(lower(i, i));
			return T{2} * sum;
		}
	} // namespace cholesky_detail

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

		[[nodiscard]] auto solve_lower(Element<Space, T> x) const noexcept
			-> std::expected<Element<Space, T>, NumericError>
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
			return x;
		}

		[[nodiscard]] auto log_determinant() const noexcept -> T
		{
			return cholesky_detail::log_determinant<T>(n, lower);
		}

		[[nodiscard]] auto solve(Element<Space, T> x) const noexcept -> std::expected<Element<Space, T>, NumericError>
		{
			auto y = solve_lower(x);
			if (!y)
				return std::unexpected(y.error());
			return solve_transposed_lower(*y);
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
		const auto status = cholesky_detail::factor<T>(result.n, matrix, lower);
		if (!status)
			return std::unexpected(status.error());
		return result;
	}
} // namespace almond::math::linalg
