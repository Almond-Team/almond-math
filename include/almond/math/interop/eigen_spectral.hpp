#pragma once

#include "almond/math/linalg/spectral.hpp"

namespace almond::math::interop
{
	/// Supplied by the optional almond-math-spectral target.
	template <almond::math::detail::SupportedCoefficient T>
	[[nodiscard]] auto eigen_spectral() noexcept -> linalg::SpectralProvider<T>;
} // namespace almond::math::interop
