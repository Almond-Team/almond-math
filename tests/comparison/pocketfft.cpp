#include <array>
#include <complex>

#include "../cases/fourier.hpp"
#include "almond/math/spectral/fft/plan.hpp"
#include "providers.hpp"

#if !__has_include(<pocketfft_hdronly.h>)
#error Run tools/spectral/prepare.ps1 -Names pocketfft to prepare the CPU reference
#else
#include <pocketfft_hdronly.h>

namespace almond::math::tests
{
	void reference_fft(std::span<std::complex<double>> data, std::array<unsigned, 3> shape, unsigned batches,
	                   bool inverse, double scale)
	{
		using Pair = std::complex<double>;
		auto [x, y, z] = shape;
		const auto w = std::ptrdiff_t(sizeof(Pair));
		if (!x || !y || !z || !batches || data.size() != std::size_t(x) * y * z * batches)
			throw std::invalid_argument("FFT reference shape");
		const pocketfft::stride_t strides{w * x * y * z, w * x * y, w * x, w};
		pocketfft::c2c({batches, z, y, x}, strides, strides, {3, 2, 1}, !inverse, data.data(), data.data(), scale);
	}
	auto pocketfft_control() -> bool
	{
		using Pair = std::complex<double>;
		const std::array<Pair, 4> impulse{0., 1., 0., 0.};
		std::array<Pair, 4> spectrum{};
		pocketfft::c2c({4}, {sizeof(Pair)}, {sizeof(Pair)}, {0}, true, impulse.data(), spectrum.data(), 1.);
		const std::array<Pair, 4> expected{1., Pair{0., -1.}, -1., Pair{0., 1.}};
		if (spectrum != expected)
			return false;
		using namespace cases::fourier;
		for (auto n : {1uz, 4uz, 11uz, 24uz, 105uz})
			for (auto sign : signs)
				for (auto norm : norms)
				{
					auto x = signal<double>(n, sign);
					std::vector<C<double>> y(n);
					if (!spectral::dft<double>(x, y, sign, norm))
						return false;
					std::vector<Pair> a(n), b(n);
					for (std::size_t i = 0; i < n; i++)
						a[i] = {x[i].real, x[i].imaginary};
					pocketfft::c2c({n}, {sizeof(Pair)}, {sizeof(Pair)}, {0}, sign == spectral::Direction::forward,
					               a.data(), b.data(), factor(n, sign, norm));
					for (std::size_t i = 0; i < n; i++)
						if (!close(y[i], C<double>{b[i].real(), b[i].imag()}))
							return false;
				}
		for (auto n : {1uz, 6uz, 7uz, 8uz, 105uz, 257uz, 65537uz})
			for (auto sign : signs)
			{
				auto x = signal<double>(n, sign);
				auto plan = Plan<double>::make(n, {Transform::c2c, sign, Normalization::none}).value();
				std::vector<C<double>> y(n), scratch(plan.scratch_size());
				if (!plan.execute(x, y, scratch))
					return false;
				std::vector<Pair> a(n), b(n);
				for (std::size_t i = 0; i < n; i++)
					a[i] = {x[i].real, x[i].imaginary};
				pocketfft::c2c({n}, {sizeof(Pair)}, {sizeof(Pair)}, {0}, sign == spectral::Direction::forward, a.data(),
				               b.data(), 1.);
				for (std::size_t i = 0; i < n; i++)
					if (!close(y[i], C<double>{b[i].real(), b[i].imag()}, 1e-10))
						return false;
			}
		return true;
	}
} // namespace almond::math::tests
#endif
