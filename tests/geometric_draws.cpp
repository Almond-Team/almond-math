#include "almond/math/sampling/geometric.hpp"

namespace almond::math::tests
{
	auto geometric_draws() -> bool
	{
		using G = sampling::Geometric<geometry::frame::World>;
		using S = geometry::Segment<double, geometry::frame::World>;
		constexpr probability::Support s{3, 5};
		constexpr double pi = std::numbers::pi;
		const G::Point a{}, b{linalg::make_vec<double, geometry::frame::World>(0., 0., 4.)};
		const auto line = S::make(a, b);
		if (!line || S::make(b, b) || G::segment(s, *line, 1) || G::circle(s, 0, .1) || G::disk(s, -1, .1, .2) ||
		    G::sphere_surface(s, 0, .1, .2) || G::ball(s, 0, .1, .2, .3) || G::cone(s, 1, .1, .2) ||
		    G::sphere(s, -.1, .1) || G::hemisphere(s, 0, 1) || G::cosine_hemisphere(s, NAN, 0))
			return false;
		auto near = [](double x, double y)
		{
			return std::abs(x - y) < 1e-12;
		};
		constexpr unsigned n = 4096;
		double disk = 0, ball = 0, cosine = 0, height = 0, cap = 0, full = 0;
		for (unsigned i = 0; i < n; ++i)
		{
			const double u = (i + .5) / n, v = double((i * 193) % n) / n;
			const auto x = G::segment(s, *line, u);
			const auto ring = G::circle(s, 2, v);
			const auto d = G::disk(s, 2, u, v);
			const auto surface = G::sphere_surface(s, 2, u, v);
			const auto volume = G::ball(s, 2, v, .25, u);
			const auto sphere = G::sphere(s, u, v), hemi = G::hemisphere(s, u, v), c = G::cosine_hemisphere(s, u, v),
					   cone = G::cone(s, .75, u, v);
			if (!x || !ring || !d || !surface || !volume || !sphere || !hemi || !c || !cone)
				return false;
			const auto r2 = [](auto& item)
			{
				auto p = item->value.coordinates();
				return linalg::dot(p, p);
			};
			const auto check = [&](auto& item, double measure)
			{
				return item->weight.support() == s && near(item->weight.value() * measure, 1);
			};
			if (!near(x->value.coordinates()[2], 4 * u) || !check(x, 4) || !near(r2(ring), 4) || !check(ring, 4 * pi) ||
			    ring->value.coordinates()[2] != 0 || r2(d) > 4 || d->value.coordinates()[2] != 0 || !check(d, 4 * pi) ||
			    !near(r2(surface), 4) || !check(surface, 16 * pi) || r2(volume) > 4 || !check(volume, 32 * pi / 3) ||
			    !near(r2(sphere), 1) || !check(sphere, 4 * pi) || !near(r2(hemi), 1) || !check(hemi, 2 * pi) ||
			    !near(r2(c), 1) || !near(r2(cone), 1) || !check(cone, .5 * pi))
				return false;
			double z = c->value.coordinates()[2], h = hemi->value.coordinates()[2], k = cone->value.coordinates()[2];
			if (!near(c->weight.value() * pi, z) || z < 0 || h < 0 || k < .75)
				return false;
			disk += r2(d);
			ball += r2(volume);
			cosine += z;
			height += h;
			cap += k;
			full += sphere->value.coordinates()[2];
		}
		return near(disk / n, 2) && std::abs(ball / n - 2.4) < 2e-6 && std::abs(cosine / n - 2. / 3) < 1e-6 &&
		       near(height / n, .5) && near(cap / n, .875) && near(full / n, 0);
	}
} // namespace almond::math::tests
