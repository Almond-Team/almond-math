#include "almond/math/spectral/fft/product.hpp"
#include "cases/fourier.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto fft_products() -> bool
	{
		using namespace cases::fourier;
		using P = ProductPlan<double>;
		if (P::make(SIZE_MAX, 1, Product::correlation) || P::make(0, 3, Product::convolution) ||
		    P::make(3, 4, Product::correlation, 3))
			return false;
		for (auto norm : norms)
			for (auto kind : {Product::correlation, Product::convolution})
				for (auto nx : {1uz, 2uz, 5uz})
					for (auto ny : {2uz, 7uz})
						for (auto period : {0uz, std::max(nx, ny), 11uz})
						{
							auto p = P::make(nx, ny, kind, period, norm).value();
							auto x = signal<double>(nx, Direction::forward), y = signal<double>(ny, Direction::inverse);
							std::vector<double> a(nx), b(ny), result(p.size()), direct(p.size());
							std::vector<C<double>> z(p.size()), ref(p.size()), work(p.scratch_size());
							if (p.first_lag() != (kind == Product::correlation && !period ? 1 - std::ptrdiff_t(nx) : 0))
								return false;
							for (std::size_t i = 0; i < nx; i++)
								for (std::size_t j = 0; j < ny; j++)
								{
									auto k = kind == Product::convolution ? i + j :
									         period                       ? period + j - i :
									                                        nx - 1 + j - i;
									if (period)
										k %= period;
									a[i] = x[i].real;
									b[j] = y[j].real;
									direct[k] += a[i] * b[j];
									ref[k] = ref[k] +
									         (kind == Product::correlation ? numbers::conjugate(x[i]) : x[i]) * y[j];
								}
							if (p.execute(a, b, result, std::span{work}.first(work.size() - 1)) ||
							    !p.execute(a, b, result, work) || !p.execute(x, y, z, work))
								return false;
							for (std::size_t i = 0; i < p.size(); i++)
								if (!close(z[i], ref[i]) || std::abs(result[i] - direct[i]) > 1.e-12)
									return false;
						}
		for (auto period : {0uz, 2uz})
		{
			auto p = P::make(2, 2, Product::convolution, period).value();
			std::vector<C<double>> scratch(p.scratch_size());
			std::vector<double> y(p.size());
			if (!p.execute(std::array{1., 2.}, std::array{3., 4.}, y, scratch) || std::abs(y[1] - 10) > 1e-12 ||
			    std::abs(y[0] - (period ? 11 : 3)) > 1e-12 || (!period && std::abs(y[2] - 8) > 1e-12))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
