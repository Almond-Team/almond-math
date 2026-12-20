#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>

#include "almond/math/core/shape.hpp"

namespace almond::math
{
	namespace detail
	{
		[[nodiscard]] constexpr auto size_product(std::size_t x, std::size_t y) noexcept -> std::optional<std::size_t>
		{
			if (y && x > std::numeric_limits<std::size_t>::max() / y)
				return std::nullopt;
			return x * y;
		}
		[[nodiscard]] constexpr auto size_sum(std::size_t x, std::size_t y) noexcept -> std::optional<std::size_t>
		{
			if (y > std::numeric_limits<std::size_t>::max() - x)
				return std::nullopt;
			return x + y;
		}
	} // namespace detail

	[[nodiscard]] constexpr auto checked_power(std::size_t n, std::size_t degree) noexcept -> std::optional<std::size_t>
	{
		if (degree == 0)
			return 1;
		if (n <= 1)
			return n;
		std::size_t result = 1;
		for (std::size_t i = 0; i < degree; ++i)
		{
			auto product = detail::size_product(result, n);
			if (!product)
				return std::nullopt;
			result = *product;
		}
		return result;
	}

	/// Cancel the denominator first so an intermediate product cannot overflow a valid result.
	[[nodiscard]] constexpr auto checked_binomial(std::size_t n, std::size_t k) noexcept -> std::optional<std::size_t>
	{
		if (k > n)
			return 0;
		k = std::min(k, n - k);
		std::size_t result = 1;
		for (std::size_t i = 1; i <= k; ++i)
		{
			const auto numerator = n - k + i;
			const auto divisor = std::gcd(numerator, i);
			const auto product = detail::size_product(result / (i / divisor), numerator / divisor);
			if (!product)
				return std::nullopt;
			result = *product;
		}
		return result;
	}

	/// Decodes a logical ordinal (last axis fastest), independently of physical strides.
	template <typename S>
	requires detail::is_shape<S>
	[[nodiscard]] constexpr auto logical_index(std::size_t ordinal) noexcept -> std::optional<Index<S::rank>>
	{
		if (ordinal >= S::size)
			return std::nullopt;
		Index<S::rank> index{};
		for (auto axis = S::rank; axis > 0; --axis)
		{
			const auto extent = S::extents.at(axis - 1);
			index.at(axis - 1) = ordinal % extent;
			ordinal /= extent;
		}
		return index;
	}

	template <typename S>
	requires detail::is_shape<S>
	[[nodiscard]] constexpr auto logical_ordinal(const Index<S::rank>& index) noexcept -> std::optional<std::size_t>
	{
		std::size_t ordinal = 0;
		for (std::size_t i = 0; i < S::rank; ++i)
		{
			if (index.at(i) >= S::extents.at(i))
				return std::nullopt;
			ordinal = ordinal * S::extents.at(i) + index.at(i);
		}
		return ordinal;
	}

	template <typename S>
	requires detail::is_shape<S>
	[[nodiscard]] constexpr auto packed_strides() noexcept -> Index<S::rank>
	{
		Index<S::rank> strides{};
		std::size_t stride = 1;
		for (std::size_t i = 0; i < S::rank; ++i)
		{
			strides.at(i) = stride;
			stride *= S::extents.at(i);
		}
		return strides;
	}

	template <typename S>
	requires detail::is_shape<S>
	[[nodiscard]] constexpr auto checked_offset(const Index<S::rank>& index, const Index<S::rank>& strides,
	                                            std::size_t capacity) noexcept -> std::optional<std::size_t>
	{
		if (capacity == 0)
			return std::nullopt;
		std::size_t offset = 0;
		for (std::size_t i = 0; i < S::rank; ++i)
		{
			const auto stride = strides.at(i);
			const auto position = index.at(i);
			if (!stride || position >= S::extents.at(i) || position > (capacity - 1 - offset) / stride)
				return std::nullopt;
			offset += position * stride;
		}
		return offset;
	}
} // namespace almond::math
