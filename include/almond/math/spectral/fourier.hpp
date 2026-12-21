#pragma once

#include <cstddef>
#include <expected>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::spectral
{
	/// The original real length is necessary to distinguish even and odd half spectra.
	struct RealSpectrum
	{
		std::size_t length;
		std::size_t bins;
		std::size_t in_place_scalars;

		[[nodiscard]] constexpr auto has_nyquist() const noexcept -> bool
		{
			return length % 2 == 0;
		}
	};

	[[nodiscard]] auto real_spectrum(std::size_t length) noexcept -> std::expected<RealSpectrum, NumericError>;
} // namespace almond::math::spectral
