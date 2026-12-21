#pragma once
#include <numbers>
#include <vector>

#include "almond/math/spectral/fft/dft.hpp"
namespace almond::math::tests::cases::fourier
{
	using namespace spectral;
	inline constexpr std::array norms{Normalization::backward, Normalization::forward, Normalization::ortho,
	                                  Normalization::none};
	inline constexpr std::array signs{Direction::forward, Direction::inverse};
	template <class T>
	using C = numbers::Complex<T>;
	template <class T>
	auto signal(std::size_t n, Direction direction)
	{
		std::vector<C<T>> x(n);
		for (std::size_t i = 0; i < n; i++)
		{
			const double t = double(i) + (direction == Direction::forward ? .3 : 1.75);
			x[i] = {T(std::sin(t * 1.58) + .03), T(std::cos(t * .73) - .12)};
		}
		return x;
	}
	template <class T, class U>
	auto close(C<T> a, C<U> b, double tolerance = 1e-12) -> bool
	{
		return std::hypot(a.real - b.real, a.imaginary - b.imaginary) <=
		       tolerance * (1 + std::hypot(b.real, b.imaginary));
	}
	inline auto factor(std::size_t n, Direction d, Normalization norm) -> double
	{
		switch (norm)
		{
			case Normalization::none:
				return 1;
			case Normalization::ortho:
				return std::sqrt(1. / double(n));
			case Normalization::forward:
				return d == Direction::forward ? 1. / double(n) : 1.;
			case Normalization::backward:
				return d == Direction::inverse ? 1. / double(n) : 1.;
		}
		return NAN;
	}
} // namespace almond::math::tests::cases::fourier
