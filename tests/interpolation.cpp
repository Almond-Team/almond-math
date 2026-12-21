#include <array>

#include "almond/math/calculus/samples.hpp"
#include "almond/math/geometry/arc_length.hpp"
#include "almond/math/interpolation.hpp"
namespace
{
	namespace ip = almond::math::interpolation;
	using namespace ip;
	auto node_cases() -> bool
	{
		const std::array x{0., 1., 3.}, y{0., 1., 9.};
		const auto s = Samples<double>::make(x, y);
		if (!s || s->linear(0) != 0 || s->linear(3) != 9 || s->linear(1) != 1 || s->linear(2) != 5 || s->linear(4))
			return false;
		const auto line = Samples<double>::make(x, std::array{0., 1., 7.}).value();
		if (line.slope(1) || line.slope(1, Side::left) != 1 || line.slope(1, Side::right) != 3 ||
		    line.linear(4, Boundary::clamp) != 7 || line.linear(4, Boundary::extrapolate) != 10 ||
		    line.linear(4, Boundary::reflect) != 4 || line.linear(4, Boundary::periodic) != 1)
			return false;
		return !Samples<double>::make(x, std::array{1., 2.}) && !Samples<double>::make(std::array{1., 2., 2.}, y) &&
		       !Samples<double>::make(x, std::array{0., 1., std::numeric_limits<double>::infinity()});
	}
	auto global_cases() -> bool
	{

		const auto data = Samples<double>::make(std::array{0., 1., 3.}, std::array{0., 1., 9.}).value();
		for (auto method : {GlobalMethod::lagrange, GlobalMethod::newton})
		{
			auto p = GlobalPolynomial<double>::prepare(data, method);
			if (!p || p->evaluate(0) != 0 || p->evaluate(1) != 1 || p->evaluate(3) != 9 || p->evaluate(4))
				return false;
			for (double x : {.25, .875, 2., 2.75})
				if (std::abs(p->evaluate(x).value() - x * x) > 1.e-13)
					return false;
		}
		return true;
	}
	auto cubic_cases() -> bool
	{

		const auto data = Samples<double>::make(std::array{0., 1., 3.}, std::array{0., 1., 27.}).value();
		auto cubic = PiecewiseCubic<double>::hermite(data, std::array{0., 3., 27.});
		if (!cubic || cubic->evaluate(2.) != 8 || cubic->evaluate(2., 1) != 12 || cubic->integral(0., 3.) != 20.25 ||
		    cubic->integral(3., 1.) != -20 || cubic->evaluate(1., 2) != 6)
			return false;
		auto knots = Samples<double>::make(std::array{0., 1., 3., 6.}, std::array{1., 2., 2., 4.}).value();
		auto p = PiecewiseCubic<double>::pchip(knots);
		if (!p)
			return false;
		double last = 1;
		for (int i = 0; i <= 600; ++i)
		{
			double x = i * .01;
			auto y = p->evaluate(x);
			if (!y || *y < last || *y > 4 || (x >= 1 && x <= 3 && *y != 2))
				return false;
			last = *y;
		}
		return p->evaluate(2., 1) == 0;
	}
	auto catmull_cases() -> bool
	{

		using namespace almond::math;
		auto at = [](double x, double y)
		{
			return geometry::Point<double>{linalg::make_vec(x, y, 0.)};
		};
		auto a = at(0, 0), b = at(1, 2), c = at(3, 3), d = at(7, 2), e = at(8, 3);
		for (auto mode : {Parameterization::uniform, Parameterization::chordal, Parameterization::centripetal})
		{
			auto left = ip::catmull_rom(a, b, c, d, 1., mode), right = ip::catmull_rom(b, c, d, e, 0., mode);
			if (!left || !right ||
			    linalg::length(left->derivative.coordinates() - right->derivative.coordinates()) > 1e-14)
				return false;
			auto coincident = ip::catmull_rom(a, a, c, d, 0., mode);
			if (bool(coincident) != (mode == Parameterization::uniform))
				return false;
		}
		for (double t : {0., .25, .5, 1.})
		{
			auto old = geometry::catmull_rom(a, a, c, d, t);
			auto segment = ip::catmull_rom(a, a, c, d, t, Parameterization::uniform);
			if (!segment || !old || linalg::length((segment->point - *old).coordinates()) != 0)
				return false;
		}
		return true;
	}
	auto spline_cases() -> bool
	{

		auto p = Samples<double>::make(std::array{0., 1., 3.}, std::array{0., 1., 27.}).value();
		auto natural = spline(p), clamped = spline(p, Ends::clamped, 0., 27.);
		if (!natural || !clamped || spline(p, Ends::periodic) || std::abs(natural->evaluate(0, 2).value()) > 1e-12 ||
		    std::abs(natural->evaluate(3, 2).value()) > 1e-12 || std::abs(clamped->evaluate(2).value() - 8) > 1e-12 ||
		    std::abs(clamped->evaluate(2, 1).value() - 12) > 1e-12 ||
		    std::abs(clamped->integral(0, 3).value() - 20.25) > 1e-12)
			return false;
		auto closed =
			spline(Samples<double>::make(std::array{0., .5, 1.5, 3., 4.}, std::array{2., 3., 1., -2., 2.}).value(),
			       Ends::periodic);
		if (!closed)
			return false;
		for (unsigned k = 0; k <= 2; ++k)
		{
			if (std::abs(closed->evaluate(0, k).value() - closed->evaluate(4, k).value()) > 1e-12)
				return false;
			for (double x : {.5, 1.5, 3.})
				if (std::abs(closed->evaluate(x, k, Side::left).value() - closed->evaluate(x, k, Side::right).value()) >
				    1e-12)
					return false;
		}
		return true;
	}
	auto bezier_cases() -> bool
	{

		using Curve = BSpline<double, 2>;
		using almond::math::linalg::length;
		using almond::math::linalg::make_vec;
		const std::array controls{make_vec(1., 0.), make_vec(1., 1.), make_vec(0., 1.)};
		const double s = std::sqrt(.5);
		const std::array weights{1., s, 1.};
		const std::array knots{0., 0., 0., 1., 1., 1.};
		auto curve = Curve::make(2, knots, controls, weights).value();
		auto bezier = Curve::bezier(controls, weights).value();
		auto middle = curve.evaluate(.5).value(), tangent = curve.evaluate(.5, 1).value();
		if (std::abs(middle[0] - s) + std::abs(middle[1] - s) > 1.e-14 ||
		    std::abs(almond::math::linalg::dot(middle, tangent)) > 1.e-14)
			return false;
		auto inserted = curve.insert(.5).value();
		auto halves = inserted.split(.5).value();
		for (int i = 0; i <= 64; ++i)
		{
			const double x = i / 64.;
			auto p = curve.evaluate(x).value();
			auto& part = x < .5 ? halves.first : halves.second;
			if (std::abs(length(p) - 1) > 1.e-14 || length(part.evaluate(x).value() - p) > 1.e-13 ||
			    length(inserted.evaluate(x).value() - p) > 1.e-13 || length(bezier.evaluate(x).value() - p) > 1.e-13 ||
			    length(part.evaluate(x, 1).value() - curve.evaluate(x, 1).value()) > 1.e-12)
				return false;
		}
		auto infinity = Curve::bezier(controls, std::array{1., -1., 1.}).value().evaluate(.5);
		if (infinity || infinity.error() != almond::math::NumericError::zero_weight ||
		    Curve::make(3, knots, controls) || Curve::make(2, std::array{0., 0., 0., 1., .5, 1.}, controls) ||
		    Curve::make(2, knots, controls, std::array{1., 1.}))
			return false;
		std::array cubic{make_vec(0., 0.), make_vec(1., 0.), make_vec(2., 0.), make_vec(3., 0.),
		                 make_vec(3., 1.), make_vec(3., 2.), make_vec(3., 3.)};
		auto join = Curve::make(3, std::array{0., 0., 0., 0., 1., 1., 1., 2., 2., 2., 2.}, cubic).value();
		return join.evaluate(1.).value()[0] == 3 && !join.evaluate(1., 1) &&
		       join.evaluate(1., 1, Side::left).value()[0] == 3 && join.evaluate(1., 1, Side::right).value()[1] == 3;
	}
	auto grid_cases() -> bool
	{

		using almond::math::TensorView;
		const std::array x{0., 1., 3.};
		const std::array y{0., 2.}, z{-1., 3.};
		std::array<double, 47> storage;
		storage.fill(std::numeric_limits<double>::quiet_NaN());
		auto v = TensorView<double, 3>::make(std::span{storage}, {3, 2, 2}, {2, 10, 30}).value();
		for (unsigned i = 0; i < 3; ++i)
			for (unsigned j = 0; j < 2; ++j)
				for (unsigned k = 0; k < 2; ++k)
					v.at({i, j, k}) = x[i] + 2 * y[j] - z[k];
		using A = Axis<double>;
		using G = GridWeights<double, 3>;
		auto original = G::prepare({A{x}, A{y}, A{z}}, {2., 1., 0.}).value();
		auto swapped = G::prepare({A{z}, A{x}, A{y}}, {0., 2., 1.}).value();
		auto a = original.apply(v), b = swapped.apply(v.permute<2, 0, 1>());
		if (!a || !b || a->value != 4 || b->value != 4 || a->gradient != std::array{1., 2., -1.} ||
		    b->gradient != std::array{-1., 1., 2.} || original.support_size() != 8 || swapped.apply(v))
			return false;
		std::array<A, 64> high;
		high.fill(A{y});
		if (GridWeights<double, 64>::prepare(high, {}))
			return false;
		return !G::prepare({A{x}, A{x}, A{z}}, {4., 1., 0.});
	}
	auto kernel_cases() -> bool
	{

		using almond::math::TensorView;
		using A = Axis<double>;
		const std::array x{0., 1., 3., 5.}, y{-1., 0., 1., 4.}, z{-1., 1., 2., 4.};
		std::array<double, 64> data{};
		auto volume = TensorView<double, 3>::make(std::span{data}, {4, 4, 4}, {1, 4, 16}).value();
		for (unsigned i = 0; i < 4; ++i)
			for (unsigned j = 0; j < 4; ++j)
				for (unsigned k = 0; k < 4; ++k)
					volume.at({i, j, k}) = x[i] * x[i] + 2 * y[j] * y[j] - z[k];
		auto r = GridWeights<double, 3>::prepare({A{x, Kernel::cubic}, A{y, Kernel::cubic}, A{z, Kernel::cubic}},
		                                         {2., .5, 1.5})
		             .value()
		             .apply(volume);
		if (!r || std::abs(r->value - 3) > 1.e-13 ||
		    std::abs(r->gradient[0] - 4) + std::abs(r->gradient[1] - 2) + std::abs(r->gradient[2] + 1) > 1.e-13)
			return false;
		const std::array knots{0., 0., 0., 0., 2., 2., 2., 2.};
		A basis{knots, Kernel::bspline};
		std::array<double, 16> plane{};
		auto v = TensorView<double, 2>::make(std::span{plane}, {4, 4}, {1, 4}).value();
		for (unsigned i = 0; i < 4; ++i)
			for (unsigned j = 0; j < 4; ++j)
				v.at({i, j}) = (2. * i + 4. * j) / 3.;
		auto spline = GridWeights<double, 2>::prepare({basis, basis}, {.25, 1.25}).value().apply(v);
		if (!spline ||
		    std::abs(spline->value - 2.75) + std::abs(spline->gradient[0] - 1) + std::abs(spline->gradient[1] - 2) >
		        1.e-13)
			return false;
		const std::array line_x{0., 1., 3.}, line_y{0., 1., 7.};
		auto line = TensorView<const double, 1>::make(std::span{line_y}, {3}, {1}).value();
		using G = GridWeights<double, 1>;
		auto slope = [&](Side side)
		{
			return G::prepare({A{line_x, Kernel::linear, Boundary::reject, side}}, {1.}).value().apply(line);
		};
		if (slope(Side::unique) || slope(Side::left).value().gradient[0] != 1 ||
		    slope(Side::right).value().gradient[0] != 3)
			return false;
		auto sample = [&](Boundary policy)
		{
			return G::prepare({A{line_x, Kernel::cubic, policy}}, {-.25}).value().apply(line).value();
		};
		return sample(Boundary::clamp).gradient[0] == 0 && sample(Boundary::clamp_indices).gradient[0] != 0 &&
		       sample(Boundary::reflect).gradient[0] < 0;
	}
	auto boundary_cases() -> bool
	{

		const std::array x{0., 1., 2.}, y{0., 1., 4.};
		auto line = Samples<double>::make(x, y).value();
		auto samples = almond::math::StridedSpan<const double>::make(std::span{y}, 3).value();
		auto central = almond::math::calculus::sample_difference(samples, {1}, 0, 1.);
		return central && *central == 2 && line.slope(1, Side::left) == 1 && line.slope(1, Side::right) == 3 &&
		       !line.slope(2, Side::unique, Boundary::clamp) && line.slope(2, Side::left, Boundary::clamp) == 3 &&
		       line.slope(2, Side::right, Boundary::clamp) == 0 &&
		       line.slope(2, Side::right, Boundary::reflect) == -3 && line.linear(-.25, Boundary::periodic) == 3.25 &&
		       line.linear(5., Boundary::reflect) == 1;
	}
	auto simplex_cases() -> bool
	{

		using namespace almond::math;
		using namespace fields;
		using Query = SimplexWeights<2, double, void, 2>;
		auto at = [](double x, double y)
		{
			return Query::Point{linalg::make_vec(x, y)};
		};
		const std::array v{at(0, 0), at(1, 0), at(1, 1), at(0, 1)};
		const std::array cells{Index<3>{0, 1, 2}, Index<3>{0, 2, 3}};
		auto q = Query::prepare(v, cells, at(.5, .5));
		const std::array values{0., 1., 3., 2.};
		const std::array corners{0., 1., 3., 10., 13., 12.};
		Sampled<Site::vertex, double> samples{StridedSpan<const double>::make(std::span{values}, 4).value()};
		Sampled<Site::corner, double> seam{StridedSpan<const double>::make(std::span{corners}, 6).value()};
		if (!q || q->apply(seam) || Query::prepare(v, cells, at(2, 2)) ||
		    Query::prepare(v, std::array<Index<3>, 1>{{{0, 0, 1}}}, at(.5, .5)))
			return false;
		for (auto y : {q->apply(samples), q->apply(samples, 0), q->apply(samples, 1), q->apply(seam, 0)})
		{
			if (!y || std::abs(y->value - 1.5) + std::abs(y->gradient[0] - 1) + std::abs(y->gradient[1] - 2) > 1e-12)
				return false;
		}
		return std::abs(q->apply(seam, 1).value().value - 11.5) < 1e-12;
	}
	auto role_cases() -> bool
	{

		using namespace almond::math;
		using namespace almond::math::geometry;
		using linalg::make_vec;
		const auto x = make_vec(1., 0., 0.), y = make_vec(0., 1., 0.);
		const auto d = [](auto v)
		{
			return UnitDirection<double>::make(Direction<double>{v}).value();
		};
		auto spherical = ip::blend(d(x), d(y), .5);
		if (!spherical || std::abs(spherical->direction().coordinates()[0] - std::sqrt(.5)) > 1.e-14 ||
		    ip::blend(d(x), d(-x), .5))
			return false;
		auto key = [&](double v)
		{
			return CameraKey<double>{
				Point<double>{make_vec(v, v * v, 0.)},
				linalg::UnitQuat<double>::from_quat(linalg::Quat<double>{std::cos(v / 5), 0, 0, std::sin(v / 5)})
					.value(),
				1 + v * v};
		};
		std::array keys{key(0), key(1), key(2), key(3)}, moved = keys;
		auto offset = Displacement<double>{make_vec(5., -4., 1.)};
		for (auto& k : moved)
			k.position = k.position + offset;
		for (unsigned j : {1u, 3u})
			moved[j].rotation = linalg::UnitQuat<double>::from_quat(-moved[j].rotation.raw()).value();
		for (unsigned j = 0; j <= 32; ++j)
		{
			double t = j / 32.;
			auto original = ip::camera(keys, t).value(), changed = ip::camera(moved, t).value();
			if (linalg::length((changed.position - (original.position + offset)).coordinates()) > 1e-12 ||
			    linalg::length(linalg::rotate(original.rotation, x) - linalg::rotate(changed.rotation, x)) > 1e-12 ||
			    original.focus < keys[1].focus || original.focus > keys[2].focus)
				return false;
		}
		auto map = coordinates::polar<>();
		using C = decltype(map);
		using U = TangentSection<C>;
		auto p = C::Arguments::make({2}, {1}).value(), q = C::Arguments::make({3}, {1}).value();
		U a{fields::Anchor{map, p}, make_vec<double, coordinates::Polar<>>(1., 2.)};
		U b{fields::Anchor{map, q}, make_vec<double, coordinates::Polar<>>(3., 2.)};
		if (ip::blend(a, b, .5))
			return false;
		auto carried = ip::blend(a, b, .5,
		                         [](const U& u, auto target) -> Result<U>
		                         {
									 auto value = u.value;
									 value[1] *= u.anchor.point.components()[0] / target.point.components()[0];
									 return U{target, value};
								 });
		return carried && carried->anchor == a.anchor && carried->value[0] == 2 && carried->value[1] == 2.5;
	}
	auto curvature_cases() -> bool
	{

		using Curve = BSpline<double, 2>;
		using almond::math::linalg::make_vec;
		const auto zero = make_vec(0., 0.), x = make_vec(1., 0.);
		if (tangent(zero) || curvature(zero, x) || curvature(x, x) != 0)
			return false;
		auto circle =
			Curve::bezier(std::array{x, make_vec(1., 1.), make_vec(0., 1.)}, std::array{1., std::sqrt(.5), 1.}).value();
		for (double u : {0., .25, .5, .75, 1.})
		{
			auto v = circle.evaluate(u, 1).value(), a = circle.evaluate(u, 2).value();
			if (!tangent(v) || std::abs(curvature(v, a).value() - 1) > 1.e-13)
				return false;
		}
		return true;
	}
	auto arc_cases() -> bool
	{
		using namespace almond::math;
		using namespace geometry;
		auto v = [](double t)
		{
			return linalg::make_vec(2 * t, 0., 0.);
		};
		using A = ArcLength<double, decltype(v)>;
		std::array knots{0., 1.};
		auto a = A::prepare(knots, v);
		if (!a || std::abs(a->parameter(.25, 1e-10).value() - .5) > 1e-9 || a->parameter(-1, 1e-6) ||
		    A::prepare(knots, v, {calculus::quadrature::Rule::kronrod15, 1e-6, 0, 10}))
			return false;
		auto rest = [](double t)
		{
			return t < 1 || t > 3 ? 1. : 0.;
		};
		auto p = ArcLength<double, decltype(rest)>::prepare(std::array{0., 1., 2., 3., 4.}, rest).value();
		auto d = p.parameter(1., 1e-7);
		if (d || d.error() != ArcError::ambiguous || p.parameter(1., 1e-7, Plateau::first) != 1 ||
		    p.parameter(1., 1e-7, Plateau::last) != 3)
			return false;
		auto point = [](double t)
		{
			return Point<double>{linalg::make_vec(t, t * t, 0.)};
		};
		auto camera_velocity = [&](double t)
		{
			auto s =
				ip::catmull_rom(point(0.), point(1.), point(2.), point(3.), t, Parameterization::centripetal).value();
			return s.derivative.coordinates() * s.extent;
		};
		auto path = ArcLength<double, decltype(camera_velocity)>::prepare(knots, camera_velocity).value();
		double previous{};
		for (int i = 1; i <= 8; ++i)
		{
			auto t = path.parameter(path.length() * i / 8, 1e-7);
			if (!t)
				return false;
			auto step = calculus::quadrature::integrate(previous, *t,
			                                            [&](double x)
			                                            {
															return linalg::length(camera_velocity(x));
														},
			                                            {calculus::quadrature::Rule::clenshaw_curtis, 1e-11});
			if (!step || std::abs(step.value - path.length() / 8) > 1e-7)
				return false;
			previous = *t;
		}
		return true;
	}
} // namespace
auto interpolation() -> bool
{
	return arc_cases() && curvature_cases() && role_cases() && simplex_cases() && boundary_cases() && kernel_cases() &&
	       grid_cases() && bezier_cases() && spline_cases() && catmull_cases() && cubic_cases() && global_cases() &&
	       node_cases();
}
