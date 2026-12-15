#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::detail
{
	template <typename From, typename To, SupportedCoefficient T>
	[[nodiscard]] auto log_infinity_norm(const linalg::LinearMap<From, To, T>& matrix) noexcept -> double
	{
		auto norm = -std::numeric_limits<double>::infinity();
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			double largest{};
			for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
			{
				largest = std::max(largest, static_cast<double>(std::abs(matrix(row, column))));
			}
			if (largest > 0.0)
			{
				double scaled_sum{};
				for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
				{
					scaled_sum += std::abs(static_cast<double>(matrix(row, column))) / largest;
				}
				norm = std::max(norm, std::log2(largest) + std::log2(scaled_sum));
			}
		}
		return norm;
	}
} // namespace almond::math::detail

namespace almond::math::linalg
{
	/// Inverts a square map. A positive threshold tests its estimated reciprocal infinity-norm condition.
	/// A zero threshold disables the condition estimate. Thresholds must be in [0, 1].
	template <typename From, typename To, detail::SupportedCoefficient T>
	requires(space_traits<From>::dimension == space_traits<To>::dimension)
	[[nodiscard]] auto try_inverse(const LinearMap<From, To, T>& input,
	                               std::type_identity_t<T> threshold = T{}) noexcept
		-> std::expected<LinearMap<To, From, T>, NumericError>
	{
		if (!detail::finite(input) || !std::isfinite(threshold))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (threshold < T{} || threshold > T{1})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		constexpr auto dimension = space_traits<From>::dimension;
		Mat<dimension, dimension, double> reduced;
		Mat<dimension, dimension, double> inverse;
		std::array<double, dimension> row_scales{};
		for (std::size_t row = 0; row < dimension; ++row)
		{
			double maximum{};
			for (std::size_t column = 0; column < dimension; ++column)
			{
				maximum = std::max(maximum, static_cast<double>(std::abs(input(row, column))));
			}
			if (maximum == 0.0)
			{
				return std::unexpected(NumericError::singular);
			}
			row_scales.at(row) = maximum;
			inverse(row, row) = 1.0;
			for (std::size_t column = 0; column < dimension; ++column)
			{
				reduced(row, column) = static_cast<double>(input(row, column)) / maximum;
			}
		}
		for (std::size_t column = 0; column < dimension; ++column)
		{
			const auto row = detail::pivot_row(reduced, column);
			const auto pivot = reduced(row, column);
			if (pivot == 0.0)
			{
				return std::unexpected(NumericError::singular);
			}
			for (std::size_t index = 0; index < dimension; ++index)
			{
				if (row != column)
				{
					std::swap(reduced(row, index), reduced(column, index));
					std::swap(inverse(row, index), inverse(column, index));
				}
				reduced(column, index) /= pivot;
				inverse(column, index) /= pivot;
			}
			for (std::size_t other = 0; other < dimension; ++other)
			{
				if (other != column)
				{
					const auto factor = reduced(other, column);
					for (std::size_t index = 0; index < dimension; ++index)
					{
						reduced(other, index) -= factor * reduced(column, index);
						inverse(other, index) -= factor * inverse(column, index);
					}
				}
			}
		}
		// input = diag(row_scales) * original reduced matrix.
		LinearMap<To, From, T> result;
		for (std::size_t column = 0; column < dimension; ++column)
		{
			for (std::size_t row = 0; row < dimension; ++row)
			{
				const auto value = inverse(row, column) / row_scales.at(column);
				if (!std::isfinite(value) || std::abs(value) > static_cast<double>(std::numeric_limits<T>::max()))
				{
					return std::unexpected(NumericError::out_of_range);
				}
				result(row, column) = static_cast<T>(value);
			}
		}
		if (threshold > T{} && -(detail::log_infinity_norm(input) + detail::log_infinity_norm(result)) <
		                           std::log2(static_cast<double>(threshold)))
		{
			return std::unexpected(NumericError::ill_conditioned);
		}
		return result;
	}
} // namespace almond::math::linalg
