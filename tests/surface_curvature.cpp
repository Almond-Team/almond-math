#include "almond/math/calculus/curvature.hpp"
#include "almond/math/coordinates/atlas.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool surface_curvature()
	{
		using namespace coordinates;
		using namespace calculus;
		auto near = [](double a, double b)
		{
			return std::abs(a - b) < 1e-10;
		};
		auto check = [&](auto c, double k)
		{
			using C = decltype(c);
			using V = typename C::Local;
			auto p = *C::Arguments::make({1}, {1});
			auto q = curvature(on_chart(c), p).value();
			auto x = local::direction<double, V>(0), y = local::direction<double, V>(1);
			for (std::size_t i = 0; i < 2; ++i)
				for (std::size_t j = 0; j < 2; ++j)
					if (!near(q.ricci(i, j), q.metric(i, j) * k))
						return false;
			return near(q.scalar, 2 * k) && near(q.sectional(x, y).value(), k) && !q.sectional(x, x);
		};
		auto sp = spherical<>();
		auto base = *decltype(sp)::Arguments::make({2}, {1}, {1});
		auto a = restrict_axes<1, 2>(sp, base);
		auto b = restrict_axes<2, 1>(sp, base);
		if (!check(cartesian<2>(), 0) || !check(polar<>(), 0) || !check(a, .25) || !check(b, .25))
			return false;
		auto cy = cylindrical<>();
		auto strip = restrict_axes<1, 2>(cy, *decltype(cy)::Arguments::make({2}, {1}, {1}));
		auto sphere = [&](auto patch, bool umbilic)
		{
			auto p = *decltype(patch)::Arguments::make({1}, {1});
			auto r = immersion_curvature(patch, p).value();
			auto s = immersion_curvature(patch, p, Orientation::negative).value();
			auto e = r.eigenspaces[0];
			return r.distinct == (umbilic ? 1u : 2u) && near(r.principal[0], -.5) &&
			       near(r.principal[1], umbilic ? -.5 : 0) && near(s.mean, -r.mean) && near(r.gaussian, s.gaussian) &&
			       near(r.gaussian, umbilic ? .25 : 0.) && near(linalg::trace(e), umbilic ? 2. : 1.) &&
			       near(linalg::frobenius_norm(linalg::compose(e, e) - e), 0);
		};
		return sphere(a, true) && sphere(strip, false);
	}
} // namespace almond::math::tests
