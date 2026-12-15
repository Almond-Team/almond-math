#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>

#include "almond/math/linalg/basis.hpp"
#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::linalg
{
	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto transport_covariance(const LinearMap<From, To, T>& map,
	                                                  const LinearMap<From, From, T>& covariance) noexcept
		-> LinearMap<To, To, T>
	{
		return compose(compose(map, covariance), transpose(map));
	}

	template <typename Space, detail::SupportedCoefficient T>
	struct CovarianceAxes
	{
		LinearMap<VectorSpace<3>, Space, T> orientation;
		Vec3<T> lengths;
	};

	namespace covariance_detail
	{
		template <typename Tag>
		auto jacobi_rotate(Vec3<double, Tag>& first, Vec3<double, Tag>& second) noexcept -> bool
		{
			const auto a = length(first);
			const auto b = length(second);
			if (a == 0.0 || b == 0.0)
			{
				return false;
			}
			const auto correlation = dot(first / a, second / b);
			constexpr auto tolerance = 8.0 * std::numeric_limits<double>::epsilon();
			if (std::abs(correlation) <= tolerance)
			{
				return false;
			}
			const auto largest = std::max(a, b);
			const auto p = a / largest;
			const auto q = b / largest;
			const auto off_diagonal = (p * q) * correlation;
			if (off_diagonal == 0.0)
			{
				return false;
			}
			const auto difference = (q - p) * (q + p);
			const auto twice = 2.0 * off_diagonal;
			const auto tangent = twice / (difference + std::copysign(std::hypot(difference, twice), difference));
			const auto cosine = 1.0 / std::hypot(1.0, tangent);
			const auto sine = tangent * cosine;
			for (std::size_t row = 0; row < 3; ++row)
			{
				const auto x = first.at({row});
				const auto y = second.at({row});
				first.at({row}) = std::fma(-sine, y, cosine * x);
				second.at({row}) = std::fma(sine, x, cosine * y);
			}
			return true;
		}
	} // namespace covariance_detail

	/// Extracts principal axes of B B^T from the factor B, preserving small singular values.
	template <typename From, typename Tag, detail::SupportedCoefficient T>
	requires(space_traits<From>::dimension == 3)
	[[nodiscard]] auto principal_axes(const LinearMap<From, VectorSpace<3, Tag>, T>& factor) noexcept
		-> std::expected<CovarianceAxes<VectorSpace<3, Tag>, T>, NumericError>
	{
		using Space = VectorSpace<3, Tag>;
		if (!detail::finite(factor))
		{
			return std::unexpected(NumericError::non_finite);
		}
		CovarianceAxes<Space, T> output;
		double largest{};
		for (const auto value : std::span{factor.coefficients().data(), 9})
		{
			largest = std::max(largest, static_cast<double>(std::abs(value)));
		}
		if (largest == 0.0)
		{
			for (std::size_t i = 0; i < 3; ++i)
			{
				output.orientation(i, i) = T{1};
			}
			return output;
		}
		std::array<Vec3<double, Tag>, 3> columns{};
		for (std::size_t i = 0; i < columns.size(); ++i)
		{
			for (std::size_t row = 0; row < 3; ++row)
			{
				const auto value = static_cast<double>(factor(row, i));
				const auto scaled = value / largest;
				if (value != 0.0 && scaled == 0.0)
				{
					return std::unexpected(NumericError::out_of_range);
				}
				columns.at(i).at({row}) = scaled;
			}
		}
		constexpr auto max_sweeps = 32;
		for (int sweep = 0; sweep < max_sweeps; ++sweep)
		{
			const bool first = covariance_detail::jacobi_rotate(columns.at(0), columns.at(1));
			const bool second = covariance_detail::jacobi_rotate(columns.at(0), columns.at(2));
			const bool third = covariance_detail::jacobi_rotate(columns.at(1), columns.at(2));
			if (!first && !second && !third)
			{
				break;
			}
		}
		std::array<std::size_t, 3> order{0, 1, 2};
		const std::array norms{length(columns.at(0)), length(columns.at(1)), length(columns.at(2))};
		std::ranges::sort(order,
		                  [&](auto lhs, auto rhs)
		                  {
							  return norms.at(lhs) == norms.at(rhs) ? lhs < rhs : norms.at(lhs) > norms.at(rhs);
						  });
		const auto first = *try_normalize(columns.at(order.at(0)));
		const auto second_column = columns.at(order.at(1));
		const auto second = try_basis(first, second_column)->tangent;
		const std::array axes{first, second, cross(first, second)};
		for (std::size_t column = 0; column < 3; ++column)
		{
			const auto axis_length = norms.at(order.at(column)) * largest;
			if (!std::isfinite(axis_length) || axis_length > static_cast<double>(std::numeric_limits<T>::max()))
			{
				return std::unexpected(NumericError::out_of_range);
			}
			output.lengths.at({column}) = static_cast<T>(axis_length);
			for (std::size_t row = 0; row < 3; ++row)
			{
				output.orientation(row, column) = static_cast<T>(axes.at(column).at({row}));
			}
		}
		return output;
	}
} // namespace almond::math::linalg
