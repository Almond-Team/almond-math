#include "cases/fourier.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto direct_fourier() -> bool
	{
		using namespace cases::fourier;
		using Pair = C<double>;
		std::array<Pair, 4> impulse{Pair{}, Pair{1.}, Pair{}, Pair{}}, out{};
		const std::array expected{Pair{1.}, Pair{0., -1.}, Pair{-1.}, Pair{0., 1.}};
		if (!dft<double>(impulse, out) || dft<double>(impulse, impulse) ||
		    dft<double>(impulse, std::span{out}.first(3)))
			return false;
		for (unsigned k = 0; k < 4; k++)
			if (!close(out[k], expected[k]))
				return false;
		constexpr auto n = 17uz;
		for (auto sign : signs)
			for (auto norm : norms)
			{
				auto x = signal<double>(n, sign);
				std::array<Pair, n> y{};
				const double scale = factor(n, sign, norm);
				if (!dft<double>(x, y, sign, norm))
					return false;
				double e = 0, f = 0;
				for (std::size_t i = 0; i < n; i++)
				{
					e += (x[i] * numbers::conjugate(x[i])).real;
					f += (y[i] * numbers::conjugate(y[i])).real;
					double angle = (sign == Direction::forward ? 1. : -1.) * 6 * std::numbers::pi * double(i) / n;
					x[i] = {std::cos(angle), std::sin(angle)};
				}
				if (std::abs(f - e * n * scale * scale) > 1e-11 || !dft<double>(x, y, sign, norm))
					return false;
				for (std::size_t i = 0; i < n; i++)
					if (!close(y[i], Pair{i == 3 ? n * scale : 0.}))
						return false;
			}
		return true;
	}
} // namespace almond::math::tests
