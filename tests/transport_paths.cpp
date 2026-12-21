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
		PathOptions<double> adaptive{.2, 1.e-10, 4096, ode::Method::dopri5, 1.e-10};
		auto unit = restrict_axes<1, 2>(c, *decltype(c)::Arguments::make({1}, {1}, {1}));
		auto sphere = on_chart(unit);
		Path<O> begin{p, a * 2., z * 2.};
		auto quarter = geodesic(sphere, begin, pi / 2, adaptive);
		auto basis = prepare_frame(unit, quarter.point).value().jacobian;
		auto vector = linalg::apply(basis, quarter.velocity);
		auto normal = linalg::apply(basis, quarter.transported);
		auto position = unit.formula(quarter.point.components());
		auto carried = parallel_transport(
			sphere, begin,
			[&](double t)
			{
				return std::pair{p.components() + a * (2 * t), a * 2.};
			},
			pi / 2, adaptive);
		if (quarter.status != PathStatus::complete || carried.status != PathStatus::complete ||
		    !(quarter.length_drift + carried.length_drift + quarter.local_error < 1.e-9) ||
		    std::abs(position[1] - 1) + std::abs(vector[0] + 1) + std::abs(normal[2] - 1) > 1.e-9)
			return false;
		auto limited = adaptive;
		limited.evaluations = 3;
		auto partial = geodesic(pol, mid, 1., limited);
		if (partial.status != PathStatus::budget || partial.evaluations != 3 || partial.parameter != 0 ||
		    partial.accepted || partial.rejected != 1)
			return false;
		auto one_way = on_chart(chart<Cartesian<2>, 2>(cartesian<2>().formula));
		auto missing = change_chart(flat, one_way, init);
		if (missing || missing.error() != NumericError::unavailable)
			return false;
		auto bounded = on_chart(chart<Cartesian<2>, 2>(cartesian<2>().formula, cartesian<2>().inverse_formula,
		                                               [](const auto& y)
		                                               {
														   return y[1] < .5;
													   }));
		auto start_patch = change_chart(flat, bounded, init);
		if (!start_patch)
			return false;
		auto edge = geodesic(bounded, *start_patch, 1., adaptive);
		if (edge.status != PathStatus::boundary || edge.parameter >= .5 || .5 - edge.parameter > 1.e-7 ||
		    !edge.rejected)
			return false;
		auto restart = change_chart(bounded, flat, edge);
		if (!restart)
			return false;
		auto joined = geodesic(flat, *restart, 1., adaptive);
		if (joined.status != PathStatus::complete ||
		    joined.evaluations - edge.evaluations != 7 * (joined.accepted - edge.accepted) ||
		    std::abs(joined.point.components()[1] - 1) + std::abs(joined.velocity[1] - 1) +
		            std::abs(joined.transported[0] - 1) >
		        1e-8)
			return false;
		auto out = change_chart(pol, flat, geodesic(pol, mid, 1.)).value();
		return std::abs(out.transported[0] - 1) < 1e-8 && std::abs(out.point.components()[1] - 1) < 1e-8;
	}
} // namespace almond::math::tests
