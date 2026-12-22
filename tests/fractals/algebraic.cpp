#include "almond/math/fractals/algebraic.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_algebraic() -> bool
	{
		using namespace fractals;
		using Q = linalg::Quat<double>;
		using S = numbers::SplitQuat<double>;
		using D = numbers::Dual<double>;
		using H = numbers::SplitComplex<double>;
		using enum ProductOrder;
		using enum dynamics::Stop;
		const Q one{1, 0, 0, 0}, i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1};
		if (AlgebraicMap<Q>{}.directional(i, j) != Q{})
			return false;
		const auto nil = algebraic_orbit(AlgebraicMap<S>{}, S{0, 10, 10, 0}, 1);
		if (nil.last != S{} || nil.stop != budget || algebraic_orbit(AlgebraicMap<D>{}, D{0, 300}, 1).last != D{} ||
		    algebraic_orbit(AlgebraicMap<D>{}, D{2, 0}, 1).stop != escaped ||
		    algebraic_orbit(AlgebraicMap<H>{}, H{.75, .75}, 2).stop != escaped ||
		    algebraic_orbit(AlgebraicMap<Q>{}, i * 3., 1).stop != escaped)
			return false;
		const Q c{-.25, .25, .125, -.125};
		auto in_plane = [&](Q z)
		{
			return linalg::length(linalg::cross(z.imaginary(), c.imaginary())) < 1e-12;
		};
		auto result = algebraic_orbit(AlgebraicMap<Q>{c}, Q{}, 20,
		                              [&](Q z, auto, auto)
		                              {
										  if (!in_plane(z))
											  throw std::runtime_error("invariant plane");
									  });
		if (result.index != 20 || result.stop != budget)
			return false;
		const Q q = one + i;
		const std::array maps{AlgebraicMap<Q>{c, left, j}, AlgebraicMap<Q>{c, sandwich, j},
		                      AlgebraicMap<Q>{c, two_sided, j, k}};
		const std::array expected{(-2.) * k + c, 2. * j + c, (-2.) * one + c};
		for (unsigned n = 0; n < maps.size(); ++n)
		{
			auto step = algebraic_orbit(maps[n], q, 1);
			if (step.last != expected[n] || in_plane(maps[n](c)))
				return false;
			const auto v = (maps[n](q + j * .5) - maps[n](q - j * .5));
			if (v != maps[n].directional(q, j))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
