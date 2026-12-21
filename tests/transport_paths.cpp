#include "almond/math/calculus/geodesic.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool transport_paths()
	{
		using namespace coordinates;
		using namespace calculus;
		constexpr double pi = std::numbers::pi;
		auto c = spherical<double, void, SignedAzimuth>();
		auto patch = restrict_axes<1, 2>(c, *decltype(c)::Arguments::make({2}, {1}, {1}));
		auto op = on_chart(patch);
		using O = decltype(op);
		auto p = *O::Point::make({pi / 2}, {0});
		auto a = local::direction<double, O::V>(1) * .5;
		auto z = local::direction<double, O::V>(0) * (-.5);
		Path<O> start{p, a, z};
		auto r = geodesic(op, start, pi);
		auto frame = prepare_frame(patch, r.point).value();
		auto y = patch.formula(r.point.components());
		auto v = linalg::apply(frame.jacobian, r.velocity);
		auto w = linalg::apply(frame.jacobian, r.transported);
		auto back = geodesic(op, r, 0);
		auto pt = parallel_transport(
			op, start,
			[&](double t)
			{
				return std::pair{p.components() + a * t, a};
			},
			pi);
		if (r.status != PathStatus::complete || std::abs(y[1] - 2) > 1e-10 || std::abs(v[0] + 1) > 1e-9 ||
		    std::abs(w[2] - 1) > 1e-10 || std::abs(back.point.components()[1]) > 1e-9 || pt.length_drift > 1e-9 ||
		    pt.status != PathStatus::complete)
			return false;
		if (geodesic(op, start, pi, {0.1, 1e-9, 1}).status != PathStatus::budget)
			return false;
		auto stop = geodesic(op, start, 8.);
		if (stop.status != PathStatus::boundary || std::abs(stop.parameter - 2 * pi) > 1e-6)
			return false;
		auto flat = on_chart(cartesian<2>());
		auto pol = on_chart(polar<double, void, SignedAzimuth>());
		using P = decltype(flat);
		auto dx = local::direction<double, P::V>(0);
		auto dy = local::direction<double, P::V>(1);
		auto init = Path<P>{*P::Point::make({1}, {0}), dy, dx};
		auto mid = change_chart(flat, pol, init).value();
		auto out = change_chart(pol, flat, geodesic(pol, mid, 1.)).value();
		return std::abs(out.transported[0] - 1) < 1e-8 && std::abs(out.point.components()[1] - 1) < 1e-8;
	}
} // namespace almond::math::tests
