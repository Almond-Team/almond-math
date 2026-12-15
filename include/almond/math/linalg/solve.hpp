#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <expected>
#include <limits>
#include <utility>

#include "almond/math/linalg/inverse.hpp"

namespace almond::math::linalg
{
	/// Solves a small square system with scaled partial pivoting.
	template <typename From, typename To, detail::SupportedCoefficient T>
	requires(space_traits<From>::dimension == space_traits<To>::dimension && space_traits<From>::dimension >= 2 &&
	         space_traits<From>::dimension <= 4)
	[[nodiscard]] auto try_solve(const LinearMap<From, To, T>& matrix, const Element<To, T>& rhs,
	                             std::type_identity_t<T> threshold = T{}) noexcept
		-> std::expected<Element<From, T>, NumericError>
	{
		if (!detail::finite(matrix) || !detail::finite(rhs) || !std::isfinite(threshold))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (threshold < T{} || threshold > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		constexpr auto dimension = space_traits<From>::dimension;
		Mat<dimension, dimension, double> reduced;
		std::array<double, dimension> rows{};
		std::array<double, dimension> values{};
		for (std::size_t row = 0; row < dimension; ++row)
		{
			auto& scale = rows.at(row);
			for (std::size_t column = 0; column < dimension; ++column)
			{
				scale = std::max(scale, std::abs(static_cast<double>(matrix(row, column))));
			}
			if (scale == 0.0)
			{
				return std::unexpected(NumericError::singular);
			}
			for (std::size_t column = 0; column < dimension; ++column)
			{
				reduced(row, column) = static_cast<double>(matrix(row, column)) / scale;
			}
			values.at(row) = static_cast<double>(rhs.at({row})) / scale;
			if (!std::isfinite(values.at(row)))
			{
				return std::unexpected(NumericError::out_of_range);
			}
		}

		for (std::size_t column = 0; column < dimension; ++column)
		{
			const auto row = detail::pivot_row(reduced, column);
			if (reduced(row, column) == 0.0)
			{
				return std::unexpected(NumericError::singular);
			}
			if (row != column)
			{
				for (std::size_t i = column; i < dimension; ++i)
				{
					std::swap(reduced(row, i), reduced(column, i));
				}
				std::swap(values.at(row), values.at(column));
			}
			for (std::size_t below = column + 1; below < dimension; ++below)
			{
				const auto factor = reduced(below, column) / reduced(column, column);
				for (auto i = column + 1; i < dimension; ++i)
				{
					reduced(below, i) = std::fma(-factor, reduced(column, i), reduced(below, i));
				}
				values.at(below) = std::fma(-factor, values.at(column), values.at(below));
			}
		}

		if (threshold > T{})
		{
			Mat<dimension, dimension, double> normalized;
			const auto scale = std::ranges::max(rows);
			for (std::size_t row = 0; row < dimension; ++row)
			{
				for (std::size_t column = 0; column < dimension; ++column)
				{
					normalized(row, column) = static_cast<double>(matrix(row, column)) / scale;
				}
			}
			const auto condition = try_inverse(normalized, static_cast<double>(threshold));
			if (!condition)
			{
				return std::unexpected(NumericError::ill_conditioned);
			}
		}

		Element<From, T> result;
		double shift = 1.0;
		for (auto end = dimension; end != 0; --end)
		{
			const auto row = end - 1;
			auto& x = values.at(row);
			for (auto column = end; column < dimension; ++column)
			{
				x = std::fma(-reduced(row, column), values.at(column), x);
			}
			x /= reduced(row, row);
			if (!std::isfinite(x) || std::abs(x) > static_cast<double>(std::numeric_limits<T>::max()))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			result.at({row}) = static_cast<T>(x);
			shift = std::max(shift, std::abs(x));
		}
		constexpr auto tolerance = (8.0 * dimension) * static_cast<double>(std::numeric_limits<T>::epsilon());
		for (std::size_t row = 0; row < dimension; ++row)
		{
			const auto b = (static_cast<double>(rhs.at({row})) / rows.at(row)) / shift;
			auto residual = -b;
			auto bound = std::abs(b);
			for (std::size_t column = 0; column < dimension; ++column)
			{
				const auto a = static_cast<double>(matrix(row, column)) / rows.at(row);
				const auto x = static_cast<double>(result.at({column})) / shift;
				bound += std::abs(a * x);
				residual = std::fma(a, x, residual);
			}
			if (std::abs(residual) > tolerance * bound)
			{
				return std::unexpected(NumericError::ill_conditioned);
			}
		}
		return result;
	}
} // namespace almond::math::linalg
