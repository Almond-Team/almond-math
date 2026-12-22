#include <array>
#include <complex>
#include <cstdio>

#include "almond/math/fractals/complex_maps.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <class T>
		auto complex_cases() -> bool
		{
			using namespace fractals;
			using enum ComplexMap;
			using C = numbers::Complex<T>;
			using F = Formula<T>;
			using M = Memory<T>;
			using dynamics::Fault;
			const C zero{}, one{1}, two{2};
			const F ph{phoenix, zero, C{T{.5}}};
			auto first = complex_step(M{one, two}, ph);
			if (!first || *first != M{two, one} || complex_step(*first, ph) != M{C{T{4.5}}, two} ||
			    complex_step(M{one, zero}, ph)->z != one)
				return std::fprintf(stderr, "Phoenix, %zu bytes\n", sizeof(T)), false;
			const F rational{rational_julia, one, two, one};
			const F magnet1{magnet, zero};
			if (complex_step(M{two}, rational)->z != C{7} || complex_step(M{two}, magnet1)->z != C{T{2.25}} ||
			    complex_step(M{one}, rational) != std::unexpected(Fault::singular) ||
			    complex_step(M{one}, magnet1) != std::unexpected(Fault::singular))
				return std::fprintf(stderr, "Rational, %zu bytes\n", sizeof(T)), false;
			for (auto family : {sine, cosine, exponential})
			{
				const std::complex<double> z{.5, -.25};
				const auto ref = family == sine ? std::sin(z) : family == cosine ? std::cos(z) : std::exp(z);
				const auto result = complex_step(M{C{T{.5}, T{-.25}}}, F{family, one});
				const auto tolerance = std::is_same_v<T, float> ? 2e-6 : 2e-13;
				if (!result || std::abs(result->z.real - ref.real() - 1) > tolerance ||
				    std::abs(result->z.imaginary - ref.imag()) > tolerance)
					return std::fprintf(stderr, "Function %d, %zu bytes\n", int(family), sizeof(T)), false;
				const C huge = family == exponential ? C{1000} : C{0, 1000};
				if (complex_step(M{huge}, F{family, zero}) != std::unexpected(Fault::nonfinite))
					return std::fprintf(stderr, "Huge input %d, %zu bytes\n", int(family), sizeof(T)), false;
			}
			const std::array<Operation<T>, 2> hybrid{Power<T>{PowerMap::julia, one}, ph};
			const auto r = complex_orbit(M{one}, Sequence<T>{hybrid}, 2);
			if (r.last != M{C{T{4.5}}, two})
				return std::fprintf(stderr, "Hybrid %d, %zu bytes\n", int(r.stop), sizeof(T)), false;
			return r.last == M{C{T{4.5}}, two} &&
			       complex_orbit(M{one}, Sequence<T>{}, 2).stop == dynamics::Stop::invalid_parameters;
		}
	} // namespace
	auto fractal_complex() -> bool
	{
		return complex_cases<float>() && complex_cases<double>();
	}
} // namespace almond::math::tests
