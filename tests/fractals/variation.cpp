#include "almond/math/calculus.hpp"
#include "almond/math/fractals/differential.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_variation() -> bool
	{
		using namespace fractals;
		using C = numbers::Complex<double>;
		using M = Memory<double>;
		using F = Formula<double>;
		using Op = Operation<double>;
		const C z{.5, -.25}, c{-.125, .25}, prev{.25, -.25}, dz{.125, .25}, dc{-.5, .125}, dp{1, .5};
		const auto close = [](C a, C b, double tol = 1e-8)
		{
			return std::hypot(a.real - b.real, a.imaginary - b.imaginary) < tol;
		};
		const auto quadratic = [](auto x, auto y, auto a, auto b)
		{
			return linalg::make_vec(x * x - y * y + a, x * y + y * x + b);
		};
		const auto ad = calculus::jvp(quadratic, calculus::at(z.real, z.imaginary, c.real, c.imaginary),
		                              calculus::along(dz.real, dz.imaginary, dc.real, dc.imaginary));
		using enum ComplexMap;
		for (const auto& op : std::array<Op, 10>{
				 Power<double>{PowerMap::julia, c}, Power<double>{PowerMap::multicorn, c, 3},
				 Power<double>{PowerMap::burning_ship, c}, Power<double>{PowerMap::multibrot, c, 5},
				 F{phoenix, c, prev}, F{rational_julia, c}, F{magnet, c}, F{sine, c}, F{cosine, c}, F{exponential, c}})
		{
			const auto v = variation(op, {z, prev}, {dz, dp}, dc);
			const auto jac = step_jacobian(op, {z, prev});
			if (!v.tangent || !jac)
				return false;
			const std::array input{dz.real, dz.imaginary, dp.real, dp.imaginary, dc.real, dc.imaginary};
			std::array<double, 4> y{};
			for (std::size_t i = 0; i < 4; ++i)
				for (std::size_t j = 0; j < 6; ++j)
					y[i] += (*jac)(i, j) * input[j];
			if (!close(v.tangent->z, C{y[0], y[1]}) || C{y[2], y[3]} != dz)
				return false;
			const auto sample = [&](double h)
			{
				auto perturbed = op;
				std::visit(
					[&](auto& p)
					{
						p.c = p.c + h * dc;
					},
					perturbed);
				return Sequence<double>{{&perturbed, 1}}.step(M{z + h * dz, prev + h * dp}, 0, 0)->z;
			};
			for (double h : {1e-5, 5e-6})
				if (!close(v.tangent->z, (.5 / h) * (sample(h) - sample(-h))))
					return false;
		}
		const Op ship = Power<double>{PowerMap::burning_ship, {}};
		const auto kink = variation(ship, M{C{0, 1}}, {dz});
		if (!kink.value || kink.value->z != C{-1} || kink.tangent != std::unexpected(DifferentialError::nonsmooth))
			return false;
		const auto escaped = power_orbit(PowerMap::mandelbrot, C{3}, 3);
		const auto channels = characteristics(escaped);
		return channels && std::abs(channels->potential - .5 * std::log(3.)) < 1e-13 &&
		       std::abs(channels->smooth - 2. + std::log2(std::log(3.))) < 1e-13 &&
		       !characteristics(power_orbit(PowerMap::julia, C{}, 2)) &&
		       C{ad.derivative[0], ad.derivative[1]} ==
		           variation(Op{Power<double>{PowerMap::julia, c}}, M{z}, {dz}, dc).tangent->z;
	}
} // namespace almond::math::tests
