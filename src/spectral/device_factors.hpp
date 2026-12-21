#pragma once
#include <array>
#include <expected>
#include <limits>

#include "almond/math/core/numeric_error.hpp"
namespace almond::math::spectral::fft_detail
{
	struct Split
	{
		std::array<std::size_t, std::numeric_limits<std::size_t>::digits> lengths{};
		std::size_t count{};
	};
	auto smooth(std::size_t n) noexcept -> bool;
	auto padding(std::size_t n, std::size_t limit) noexcept -> std::expected<std::size_t, NumericError>;
	auto split(std::size_t n, std::size_t contiguous, std::size_t strided, bool balanced = true) noexcept
		-> std::expected<Split, NumericError>;
	auto next_smooth(std::size_t minimum) noexcept -> std::expected<std::size_t, NumericError>;
} // namespace almond::math::spectral::fft_detail
