#include <numbers>

#include "almond/math/fractals/julibrot.hpp"
#include "almond/math/graph.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_julibrot() -> bool
	{
		using namespace fractals;
		using C = numbers::Complex<double>;
		using Q = geometry::Point<double, void, 2>;
		using D = geometry::Displacement<double, void, 2>;
		const auto h = std::numbers::pi / 2;
		const auto input = [&](C center, double theta, double x)
		{
			return julibrot(julibrot_plane(center, theta).value(), Q{linalg::make_vec(x, 0.)},
			                D{linalg::make_vec(1., 0.)})
			    .value();
		};
		const auto start = input(C{}, 0., -2.);
		if (input(C{}, 0., 1.).orbit(4).orbit.index != 3 || start.orbit(10).escape.rule != EscapeRule::parameter_plane)
			return false;
		const auto end = input(C{-6}, h, 3.);
		if (start.z != C{} || start.c != C{-2} || start.orbit(10).orbit.last != C{2} || end.z != C{3} ||
		    end.c != C{-6} || end.orbit(10).orbit.last != C{3} || end.dc != C{} || start.dz != C{})
			return false;
		const auto x = std::sqrt(2.);
		const auto mid = input(C{-.25}, h / 2, x);
		const auto one = mid.differential(1);
		if (!one.value || std::abs(one.value->z.real - 1.75) > 1e-12 || std::abs(one.tangent->z.real - 3 / x) > 1e-12)
			return false;
		for (const auto eps : {1e-5, 5e-6})
		{
			const auto eval = [&](double u)
			{
				return input(C{-.25}, h / 2, u).differential(2).value->z.real;
			};
			if (std::abs((eval(x + eps) - eval(x - eps)) / (2 * eps) - mid.differential(2).tangent->z.real) > 1e-7)
				return false;
		}
		graph::Recorder recording;
		const auto center = recording.input<C>("center");
		const auto angle = recording.input<double>("angle");
		const auto prefix = recording.apply<std::vector<C>>(
			"central prefix",
			[](C c)
			{
				std::vector<C> values(9);
				for (unsigned i = 0; i < 8; ++i)
					values[i + 1] = values[i] * values[i] + c;
				return values;
			},
			center);
		const auto action = recording.apply<C>(
			"central variation",
			[](const std::vector<C>& ref, double theta)
			{
				const auto f = julibrot_plane(ref[1], theta).value();
				const auto p = julibrot(f, Q{}, D{linalg::make_vec(1., 0.)}).value();
				auto dz = p.dz;
				for (unsigned i = 0; i < 8; ++i)
					dz = 2. * ref[i] * dz + p.dc;
				return dz;
			},
			prefix, angle);
		graph::Execution run(recording.finish().value());
		run.set_budget(4096);
		if (!run.set(center, C{-.25}))
			return false;
		for (auto t : {0., h / 2, h})
			if (!run.set(angle, t) || run.evaluate(action) != input(C{-.25}, t, 0.).differential(8).tangent->z)
				return false;
		return run.evaluations(prefix.node) == 1 && run.evaluations(action.node) == 3;
	}
} // namespace almond::math::tests
