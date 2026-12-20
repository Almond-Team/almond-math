#pragma once

#include <cmath>
#include <cstddef>
#include <span>

#include "almond/math/linalg/matrix.hpp"
#include "almond/math/spaces/dual.hpp"

namespace almond::math::linalg
{
	/// Uses the Euclidean metric of the ordered orthonormal basis.
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto euclidean_covector(const Element<Space, T>& vector) noexcept -> Covector<Space, T>
	{
		Covector<Space, T> result;
		result.coefficients() = vector.coefficients();
		return result;
	}

	template <typename Space, LinearCoefficient T>
	[[nodiscard]] constexpr auto pair(const Covector<Space, T>& covector, const Element<Space, T>& vector) noexcept -> T
	{
		T value = coefficient_traits<T>::zero();
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			value = value + detail::coordinate(covector, i) * detail::coordinate(vector, i);
		}
		return value;
	}

	template <typename Space, detail::SupportedCoefficient T = float>
	[[nodiscard]] constexpr auto identity() noexcept -> LinearMap<Space, Space, T>
	{
		LinearMap<Space, Space, T> result;
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			result(i, i) = T{1};
		}
		return result;
	}

	template <typename Space, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto diagonal(const Element<Space, T>& entries) noexcept -> LinearMap<Space, Space, T>
	{
		LinearMap<Space, Space, T> result;
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			result(i, i) = detail::coordinate(entries, i);
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto row(const LinearMap<From, To, T>& matrix, std::size_t index) noexcept
		-> Covector<From, T>
	{
		Covector<From, T> result;
		for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
		{
			detail::coordinate(result, column) = matrix(index, column);
		}
		return result;
	}

	template <typename From, typename To, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto column(const LinearMap<From, To, T>& matrix, std::size_t index) noexcept
		-> Element<To, T>
	{
		Element<To, T> result;
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			detail::coordinate(result, row) = matrix(row, index);
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	constexpr void set_row(LinearMap<From, To, T>& matrix, std::size_t index, const Covector<From, T>& value) noexcept
	{
		for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
		{
			matrix(index, column) = detail::coordinate(value, column);
		}
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	constexpr void set_column(LinearMap<From, To, T>& matrix, std::size_t index, const Element<To, T>& value) noexcept
	{
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			matrix(row, index) = detail::coordinate(value, row);
		}
	}

	template <typename Space, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto trace(const LinearMap<Space, Space, T>& matrix) noexcept -> T
	{
		T result{};
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			result += matrix(i, i);
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] auto frobenius_norm(const LinearMap<From, To, T>& matrix) noexcept -> T
	{
		T result{};
		for (const T coefficient : std::span{matrix.coefficients().data(), LinearMap<From, To, T>::shape_type::size})
		{
			result = std::hypot(result, coefficient);
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto outer(const Element<To, T>& vector,
	                                   const Element<DualSpace<From>, T>& covector) noexcept -> LinearMap<From, To, T>
	{
		LinearMap<From, To, T> result;
		for (std::size_t i = 0; i < space_traits<From>::dimension; ++i)
		{
			set_column(result, i, scale(vector, detail::coordinate(covector, i)));
		}
		return result;
	}

	template <typename From, typename To, LinearCoefficient T>
	[[nodiscard]] constexpr auto pullback(const LinearMap<From, To, T>& map, const Covector<To, T>& covector) noexcept
		-> Covector<From, T>
	{
		Covector<From, T> result;
		for (std::size_t i = 0; i < space_traits<From>::dimension; ++i)
		{
			detail::coordinate(result, i) = pair(covector, column(map, i));
		}
		return result;
	}

	/// The algebraic dual uses a transpose without complex conjugation.
	template <typename From, typename To, CommutativeCoefficient T>
	[[nodiscard]] constexpr auto dual_map(const LinearMap<From, To, T>& a) noexcept
		-> LinearMap<dual_t<To>, dual_t<From>, T>
	{
		LinearMap<dual_t<To>, dual_t<From>, T> result;
		result.coefficients() = transpose(a).coefficients();
		return result;
	}

	/// Coordinate adjoint in orthonormal bases.
	template <typename From, typename To, CommutativeCoefficient T>
	requires InvolutiveCoefficient<T>
	[[nodiscard]] constexpr auto hermitian_adjoint(const LinearMap<From, To, T>& a) noexcept -> LinearMap<To, From, T>
	{
		auto result = transpose(a);
		for (auto& c : std::span{result.coefficients().data(), decltype(result)::shape_type::size})
			c = coefficient_traits<T>::conjugate(c);
		return result;
	}

	template <CoordinateSpace Space, LinearCoefficient T>
	requires(InvolutiveCoefficient<T> && CommutativeCoefficient<T>)
	[[nodiscard]] constexpr auto hermitian_pair(const Element<Space, T>& x, const Element<Space, T>& y) noexcept -> T
	{
		auto result = coefficient_traits<T>::zero();
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
			result = result + coefficient_traits<T>::conjugate(detail::coordinate(x, i)) * detail::coordinate(y, i);
		return result;
	}
} // namespace almond::math::linalg
