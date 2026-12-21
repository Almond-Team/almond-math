#pragma once
#include <array>
#include <complex>
#include <span>

namespace almond::math::tests
{
	[[nodiscard]] auto pocketfft_control() -> bool;
	[[nodiscard]] auto vkfft_control() -> bool;
	void reference_fft(std::span<std::complex<double>> data, std::array<unsigned, 3> shape, unsigned batches,
	                   bool inverse, double scale);
} // namespace almond::math::tests
