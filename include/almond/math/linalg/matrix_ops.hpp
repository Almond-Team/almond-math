#pragma once

#include <cmath>
#include <cstddef>
#include <span>

#include "almond/math/linalg/matrix.hpp"

namespace almond::math::linalg
{
	template <typename Space>
	requires detail::is_vector_space<Space>
	struct DualSpace {};
} // namespace almond::math::linalg

namespace almond::math
{
	template <typename Space>
	struct space_traits<linalg::DualSpace<Space>> : space_traits<Space> {};
} // namespace almond::math

namespace almond::math::linalg
{
	template <typename Space, detail::SupportedCoefficient T>
	using Covector = Element<DualSpace<Space>, T>;

	/// Uses the Euclidean metric of the ordered orthonormal basis.
	template <typename Space, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto euclidean_covector(const Element<Space, T>& vector) noexcept -> Covector<Space, T>
	{
		Covector<Space, T> result;
		result.coefficients() = vector.coefficients();
		return result;
	}

	template <typename Space, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto pair(const Covector<Space, T>& covector, const Element<Space, T>& vector) noexcept -> T
	{
		T value{};
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
		{
			value += covector.at({i}) * vector.at({i});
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
			result(i, i) = entries.at({i});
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
			result.at({column}) = matrix(index, column);
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto column(const LinearMap<From, To, T>& matrix, std::size_t index) noexcept
		-> Element<To, T>
	{
		Element<To, T> result;
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			result.at({row}) = matrix(row, index);
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	constexpr void set_row(LinearMap<From, To, T>& matrix, std::size_t index, const Covector<From, T>& value) noexcept
	{
		for (std::size_t column = 0; column < space_traits<From>::dimension; ++column)
		{
			matrix(index, column) = value.at({column});
		}
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	constexpr void set_column(LinearMap<From, To, T>& matrix, std::size_t index, const Element<To, T>& value) noexcept
	{
		for (std::size_t row = 0; row < space_traits<To>::dimension; ++row)
		{
			matrix(row, index) = value.at({row});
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
	[[nodiscard]] constexpr auto outer(const Element<To, T>& vector, const Covector<From, T>& covector) noexcept
		-> LinearMap<From, To, T>
	{
		LinearMap<From, To, T> result;
		for (std::size_t i = 0; i < space_traits<From>::dimension; ++i)
		{
			set_column(result, i, scale(vector, covector.at({i})));
		}
		return result;
	}

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto pullback(const LinearMap<From, To, T>& map, const Covector<To, T>& covector) noexcept
		-> Covector<From, T>
	{
		Covector<From, T> result;
		for (std::size_t i = 0; i < space_traits<From>::dimension; ++i)
		{
			result.at({i}) = pair(covector, column(map, i));
		}
		return result;
	}
} // namespace almond::math::linalg
