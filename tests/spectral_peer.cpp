#include "almond/math/probability/categorical.hpp"
#include "almond/math/spectral/fourier.hpp"

namespace almond::math::tests
{
	auto spectral_peer(const probability::CategoricalCdf& table, spectral::RealSpectrum shape) -> bool
	{
		const auto layout = spectral::real_spectrum(shape.length);
		return layout && layout->bins == table.thresholds().size() && table.select(.25) == 3u && !shape.has_nyquist();
	}
} // namespace almond::math::tests
