#pragma once

#include <cstddef>
#include <utility>

#include "almond/math/linalg/linear_map.hpp"

namespace almond::math::detail
{
	template <typename>
	inline constexpr bool is_hom_space = false;

	template <typename From, typename To>
	inline constexpr bool is_hom_space<linalg::HomSpace<From, To>> = true;

	template <SupportedCoefficient T>
	[[nodiscard]] constexpr auto magnitude(T value) noexcept -> T
	{
		return value < T{} ? -value : value;
	}

	template <typename From, typename To, SupportedCoefficient T>
	[[nodiscard]] constexpr auto pivot_row(const linalg::LinearMap<From, To, T>& matrix, std::size_t column) noexcept
		-> std::size_t
	{
		auto pivot = column;
		for (auto row = column + 1; row < space_traits<To>::dimension; ++row)
		{
			if (magnitude(matrix(row, column)) > magnitude(matrix(pivot, column)))
			{
				pivot = row;
			}
		}
		return pivot;
	}
} // namespace almond::math::detail

namespace almond::math::linalg
{
	/// The first dimension is the number of rows, independently of storage order.
	template <std::size_t Rows, std::size_t Columns, detail::SupportedCoefficient T = float>
	using Mat = LinearMap<VectorSpace<Columns>, VectorSpace<Rows>, T>;

	template <detail::SupportedCoefficient T = float>
	using Mat2 = Mat<2, 2, T>;

	template <detail::SupportedCoefficient T = float>
	using Mat3 = Mat<3, 3, T>;

	template <detail::SupportedCoefficient T = float>
	using Mat4 = Mat<4, 4, T>;

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto transpose(const LinearMap<From, To, T>& matrix) noexcept -> LinearMap<To, From, T>
	{
		LinearMap<To, From, T> result;
		for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
		{
			for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
			{
				result(column, row) = matrix(row, column);
			}
		}
		return result;
	}

	/// Uses partial pivoting on a copy of the input.
	template <typename From, typename To, detail::SupportedCoefficient T>
	requires(space_traits<From>::dimension == space_traits<To>::dimension)
	[[nodiscard]] constexpr auto determinant(LinearMap<From, To, T> matrix) noexcept -> T
	{
		constexpr auto dimension = space_traits<From>::dimension;
		auto result = coefficient_traits<T>::one();
		for (std::size_t column = 0; column < dimension; ++column)
		{
			const auto row = detail::pivot_row(matrix, column);
			const auto pivot = matrix(row, column);
			if (pivot == T{})
			{
				return T{};
			}
			if (row != column)
			{
				for (auto index = column; index < dimension; ++index)
				{
					std::swap(matrix(row, index), matrix(column, index));
				}
				result = -result;
			}
			result *= pivot;
			for (auto below = column + 1; below < dimension; ++below)
			{
				const auto factor = matrix(below, column) / pivot;
				for (auto index = column + 1; index < dimension; ++index)
				{
					matrix(below, index) -= factor * matrix(column, index);
				}
			}
		}
		return result;
	}
} // namespace almond::math::linalg
