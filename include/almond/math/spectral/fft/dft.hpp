#pragma once
#include "almond/math/spectral/fft/layout.hpp"
namespace almond::math::spectral
{
	/// Direct finite sum. Natural frequency order. Separate arrays, no plan or scratch.
	template <Precision T>
	[[nodiscard]] auto dft(std::span<const numbers::Complex<T>> x, std::span<numbers::Complex<T>> y,
	                       Direction direction = Direction::forward,
	                       Normalization normalization = Normalization::backward) noexcept
		-> std::expected<void, NumericError>;
} // namespace almond::math::spectral
