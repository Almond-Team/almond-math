#pragma once
#include <array>
#include <expected>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/tensor/map.hpp"

namespace almond::math::tensor
{
	template <std::size_t N>
	requires(N > 0)
	[[nodiscard]] constexpr auto kronecker_delta(std::size_t upper, std::size_t lower) noexcept
		-> std::expected<int, NumericError>
	{
		if (upper >= N || lower >= N)
			return std::unexpected(NumericError::out_of_range);
		return upper == lower ? 1 : 0;
	}

	/// The mixed tensor has one source and one target in the same frame.
	template <CoordinateSpace Space, detail::SupportedCoefficient T = float>
	[[nodiscard]] constexpr auto kronecker_delta() noexcept -> Map<Space, Space, T>
	{
		return as_tensor(linalg::identity<Space, T>());
	}

	/// Sign in the declared order of axes. No metric or factorial is included.
	template <std::size_t N>
	requires(N > 0)
	[[nodiscard]] constexpr auto levi_civita(const std::array<std::size_t, N>& indices) noexcept
		-> std::expected<int, NumericError>
	{
		int sign = 1;
		for (std::size_t i = 0; i < N; ++i)
		{
			if (indices[i] >= N)
				return std::unexpected(NumericError::out_of_range);
			for (std::size_t j = 0; j < i; ++j)
			{
				if (indices[j] == indices[i])
					sign = 0;
				else if (indices[j] > indices[i])
					sign = -sign;
			}
		}
		return sign;
	}
} // namespace almond::math::tensor
