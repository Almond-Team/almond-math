#include <limits>

#include "almond/math/spectral/fourier.hpp"

namespace almond::math::spectral
{
	auto real_spectrum(std::size_t length) noexcept -> std::expected<RealSpectrum, NumericError>
	{
		if (length == 0)
			return std::unexpected(NumericError::zero_length);
		const auto bins = length / 2 + 1;
		if (bins > std::numeric_limits<std::size_t>::max() / 2)
			return std::unexpected(NumericError::out_of_range);
		return RealSpectrum{length, bins, 2 * bins};
	}
} // namespace almond::math::spectral
