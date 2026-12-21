#include <array>
#include <limits>

#include "almond/math/gpu/spectral_records.hpp"
#include "almond/math/probability/categorical.hpp"
#include "almond/math/spectral/fourier.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	auto operation_buffers() -> bool;
	auto probability_measures() -> bool;
	auto sampling_v1() -> bool;
	auto philox_controls() -> bool;
	auto latin_designs() -> bool;
	auto dense_cholesky() -> bool;
	auto spectral_peer(const probability::CategoricalCdf& table, spectral::RealSpectrum shape) -> bool;

	auto spectral_layout() -> bool
	{
		using enum gpu::SpectralRecord;
		constexpr std::array formats{sh3,    psh3,     wave_frame, stokes,       covariance3, covariance2,
		                             philox, category, surface,    binary_chain, field};
		constexpr std::array widths{16uz, 56uz, 9uz, 13uz, 6uz, 3uz, 6uz, 4uz, 12uz, 3uz, 21uz};
		for (std::size_t i = 0; i < formats.size(); ++i)
		{
			const auto kind = formats[i];
			const gpu::SpectralLayout layout{kind, kind == field ? 4u : 0u, kind == field ? 2u : 0u};
			auto stride = 4 * widths[i];
			if (!layout.accepts(1, stride, 2, 2 * stride) || layout.accepts(2, stride, 2, 2 * stride) ||
			    layout.accepts(1, stride, 2, 2 * stride - 1) || layout.accepts(1, stride + 4, 2, 3 * stride) ||
			    layout.accepts(1, 0, 0, 0) || layout.accepts(1, stride, UINT32_MAX, SIZE_MAX))
				return false;
		}
		static_assert(gpu::SpectralLayout{field, UINT32_MAX, 1}.words() == 0);
		if (!dense_cholesky())
			return false;
		if (!operation_buffers() || !probability_measures() || !sampling_v1() || !philox_controls() || !latin_designs())
			return false;
		const auto even = spectral::real_spectrum(6);
		const auto odd = spectral::real_spectrum(7);
		const auto unit = spectral::real_spectrum(1);
		if (!even || !odd || !unit || even->bins != 4 || odd->bins != 4 || !even->has_nyquist() || odd->has_nyquist() ||
		    even->in_place_scalars != 8 || odd->in_place_scalars != 8 || unit->bins != 1 ||
		    spectral::real_spectrum(0) || spectral::real_spectrum(std::numeric_limits<std::size_t>::max()))
			return false;
		using probability::CategoricalCdf;
		const auto table = CategoricalCdf::make(std::array{0., 1., 0., 3.});
		const auto large = std::numeric_limits<double>::max();
		const auto scaled = CategoricalCdf::make(std::array{large, large, 0.});
		return table && spectral_peer(*table, *odd) && table->select(0) == 1u && !table->select(1) && scaled &&
		       scaled->select(.5) == 1u && !CategoricalCdf::make({}) && !CategoricalCdf::make(std::array{0., 0.}) &&
		       !CategoricalCdf::make(std::array{1., -1.}) && !CategoricalCdf::make(std::array{large, 1.}) &&
		       !CategoricalCdf::make(std::array{std::numeric_limits<double>::infinity()});
	}
} // namespace almond::math::tests
