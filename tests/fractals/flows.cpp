#include "almond/math/dynamics/flows.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_flows() -> bool
	{
		using namespace dynamics;
		using V = linalg::Vec3<double>;
		using linalg::make_vec;
		using namespace calculus::ode;
		V v = make_vec(1., 2., 3.);
		auto eq = [](auto a, auto b)
		{
			return linalg::length(a - b) < 1e-12;
		};
		if (!eq(Lorenz{}(0, v), make_vec(10., 23., -6.)) || !eq(Rossler{}(0, v), make_vec(-5., 1.4, -13.9)) ||
		    !eq(Chen{}(0, v), make_vec(35., 46., -7.)) || !eq(Aizawa{}(0, v), make_vec(-4.7, 8.1, -14.)) ||
		    !eq(Thomas{}(0, v), make_vec(std::sin(2.) - .208186, std::sin(3.) - .416372, std::sin(1.) - .624558)) ||
		    !eq(Duffing{}(0, make_vec(1., 2.)), make_vec(2., -.1)))
			return false;
		std::array seeds{Sample<V>{83, V{}}, Sample<V>{79, v}};
		std::array times{0., .05, .125, .25};
		Options<double> o;
		o.atol = o.rtol = 1e-11;
		auto ref = integrate(0., .25, v, Lorenz{}, o).value;
		for (int j = 0; j < 2; ++j)
		{
			std::ranges::reverse(seeds);
			bool ok = true;
			auto r = ensemble<double, V>(
				seeds, 0., times, Lorenz{}, o,
				[&](auto id, double t, V y)
				{
					if (id == 83)
						ok &= linalg::length(y) == 0;
					else
						ok &= id == 79 && linalg::length(integrate(0., t, v, Lorenz{}, o).value - y) < 1e-8;
				});
			if (!ok || r.samples != 8 || !r.evaluations || r.failed)
				return false;
		}
		auto err = [&](double h)
		{
			o.method = Method::rk4;
			o.initial = h;
			return linalg::length(integrate(0., .25, v, Lorenz{}, o).value - ref);
		};
		return err(.005) < err(.01) / 8;
	}
} // namespace almond::math::tests
