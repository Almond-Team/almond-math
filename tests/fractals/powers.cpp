#include "almond/math/fractals/power_maps.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		template <class T>
		auto powers() -> bool
		{
			using namespace fractals;
			using enum PowerMap;
			using C = numbers::Complex<T>;
			using dynamics::Stop;
			const C z{1, -2};
			for (auto family : {mandelbrot, julia, multibrot, multijulia, tricorn, multicorn, burning_ship})
			{
				const auto step = PowerStep{}(z, Power<T>{family, {}, 3}, 0);
				const C expected = family == tricorn || family == burning_ship ? C{-3, 4} :
				                   family == multicorn                         ? C{-11, -2} :
				                   family == multibrot || family == multijulia ? C{-11, 2} :
				                                                                 C{-3, -4};
				if (step != expected)
					return false;
				const auto start = power_orbit(family, z, 0, C{-1}, 3);
				const bool dynamic = family == julia || family == multijulia;
				if (start.orbit.last != (dynamic ? z : C{}) || start.map.c != (dynamic ? C{-1} : z))
					return false;
			}
			auto fixed = power_orbit(julia, C{3}, 24, C{-6});
			if (fixed.escape.radius != 3 || fixed.orbit.stop != Stop::budget || fixed.orbit.last != C{3} ||
			    power_orbit(julia, C{std::nextafter(T{3}, T{4})}, 0, C{-6}).orbit.stop != Stop::escaped)
				return false;
			if (power_orbit(multibrot, C{1}, 2, {}, 1).orbit.stop != Stop::invalid_parameters)
				return false;
			const auto border = power_orbit(mandelbrot, C{-2}, 90);
			if (border.orbit.stop != Stop::budget || border.orbit.last != C{2})
				return false;
			// Independent real-coordinate iteration on Sage's fast_mandelbrot_plot and fast_julia_plot grids.
			for (int i = -4; i <= 4; ++i)
				for (int j = -4; j <= 4; ++j)
					for (auto family : {mandelbrot, julia})
					{
						const T u = T(i) / 4, v = T(j) / 4;
						const bool dynamical = family == julia;
						T x = dynamical ? u : 0, y = dynamical ? v : 0;
						const T a = dynamical ? T{-1} : u, b = dynamical ? T{} : v;
						const double r2 = dynamical ? (3. + std::sqrt(5.)) * .5 : 4.;
						unsigned steps = 0;
						while (x * x + y * y <= r2 && steps < 10)
						{
							const T next = x * x - y * y + a;
							y = 2 * x * y + b;
							x = next;
							++steps;
						}
						const auto actual = power_orbit(family, C{u, v}, 10, C{-1});
						if (actual.orbit.index != steps || actual.orbit.last != C{x, y} ||
						    actual.orbit.stop != (x * x + y * y > r2 ? Stop::escaped : Stop::budget))
							return false;
					}
			// z^5 + c for c=1 gives 0,1,2,33.
			const auto fifth = power_orbit(multibrot, C{1}, 3, {}, 5);
			return fifth.orbit.last == C{33} && fifth.orbit.index == 3 && fifth.orbit.stop == Stop::escaped;
		}
	} // namespace
	auto fractal_powers() -> bool
	{
		return powers<float>() && powers<double>();
	}
} // namespace almond::math::tests
