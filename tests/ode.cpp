#include "almond/math/calculus/ode.hpp"
namespace
{
	using namespace almond::math;
	namespace od = calculus::ode;
	using od::Method, od::Options, od::Status;
	auto linear_cases() -> bool
	{
		for (auto m : {Method::euler, Method::midpoint, Method::rk4, Method::rk4_halves, Method::dopri5})
		{
			auto y = linalg::make_vec(3., 4.);
			auto constant = [](double, auto)
			{
				return linalg::make_vec(1., -2.);
			};
			Options<double> o{m, .3};
			o.maximum = .3;
			auto r = od::integrate(0., 1., y, constant, o);
			auto back = od::integrate(1., 0., r.value, constant, o);
			if (r.time != 1 || r.accepted != 4 || back.time != 0 ||
			    linalg::length(r.value - linalg::make_vec(4., 2.)) > 1.e-13 || linalg::length(back.value - y) > 1.e-13)
				return false;
			auto error = [&](double h)
			{
				o.initial = o.maximum = h;
				o.atol = 1.;
				return std::abs(od::integrate(
									0., 1., 1.,
									[](double, double v)
									{
										return v;
									},
									o)
				                    .value -
				                std::exp(1.));
			};
			auto ratio = error(.125) / error(.0625);
			double expected = m == Method::euler ? 2 : m == Method::midpoint ? 4 : m == Method::dopri5 ? 32 : 16;
			if (!(ratio > .75 * expected && ratio < 1.2 * expected))
				return false;
		}
		return true;
	}
	auto adaptive_cases() -> bool
	{
		auto f = [](double, double y)
		{
			return y;
		};
		Options<double> o{Method::dopri5, 1., 1e-11, 1e-11};
		o.evaluations = 7;
		auto rejected = od::integrate(0., 1., 1., f, o);
		if (rejected.status != Status::budget || rejected.accepted || rejected.rejected != 1 || rejected.time != 0 ||
		    rejected.value != 1 || rejected.evaluations != 7 || !rejected.error)
			return false;
		o.evaluations = 1000;
		auto r = od::integrate(0., 1., 1., f, o);
		if (!r.rejected || r.time != 1 || std::abs(r.value - std::exp(1.)) > 1e-10 ||
		    r.evaluations != 7 * (r.accepted + r.rejected))
			return false;
		o.minimum = 1;
		return od::integrate(0., 1., 1., f, o).status == Status::step_limit &&
		       od::integrate(1.e20, 2.e20, 1., f, o).status == Status::roundoff;
	}
	auto event_cases() -> bool
	{
		using od::Direction;
		auto field = [](double, double)
		{
			return 2.;
		};
		auto level = [](double t, double)
		{
			return t - .5;
		};
		auto noop = [](const auto&, auto) {};
		Options<double> o;
		o.maximum = o.initial = .5;
		int hits{};
		double sample{};
		auto on_hit = [&](double, double)
		{
			++hits;
		};
		auto forward = od::events(0., 1., 0., field, o, level, Direction::rising, false, on_hit, noop);
		if (hits != 1 || forward.time != 1)
			return false;
		auto back = od::events(1., 0., 2., field, o, level, Direction::falling, true, on_hit, noop);
		if (hits != 2 || back.time != .5 || back.status != Status::event)
			return false;
		o.maximum = o.initial = 1.;
		auto stop = od::events(
			0., 1., 0., field, o,
			[](double, double y)
			{
				return y - 1;
			},
			Direction::rising, true, on_hit,
			[&](auto curve, double)
			{
				sample = curve.at(.25).value();
			});
		auto touch = od::events(
			0., 1., 0., field, o,
			[](double t, double)
			{
				return (t - .5) * (t - .5);
			},
			Direction::either, true, on_hit, noop);
		return hits == 3 && touch.time == 1 && std::abs(sample - .5) < 1e-14 && std::abs(stop.time - .5) < 1e-13 &&
		       std::abs(stop.value - 1) < 1e-13;
	}
	auto mechanical_cases() -> bool
	{
		const double h = .1;
		auto field = [](double x)
		{
			return -x;
		};
		od::Phase<double> p{1., 0.};
		auto v = od::verlet(p, h, field), e = od::symplectic_euler(p, h, field), b = od::verlet(v, -h, field);
		if (std::abs(v.position - (1 - h * h / 2)) + std::abs(v.velocity + h - h * h * h / 4) +
		            std::abs(1 - b.position) + std::abs(b.velocity) >
		        1e-15 ||
		    e.position != 1 - h * h || e.velocity != -h)
			return false;
		auto drift = [](auto y)
		{
			return .5 * std::abs(y.position * y.position + y.velocity * y.velocity - 1);
		};
		double de{}, dv{};
		for (int i = 1; i <= 100000; ++i)
		{
			de = std::max(de, drift(e));
			dv = std::max(dv, drift(v));
			v = od::verlet(v, h, field);
			e = od::symplectic_euler(e, h, field);
		}
		return de > .026 && de < .0264 && dv > .001249 && dv < .001251;
	}
	template <class G, class X>
	concept RightUpdate = requires(G g, X x) { od::group_step<lie::Side::right>(g, x, 1.); };
	auto group_cases() -> bool
	{
		using namespace lie;
		struct A {};
		struct B {};
		using AB = SO<3, double, A, B>;
		static_assert(RightUpdate<AB, Tangent<Rotation<3>, double, A>> &&
		              !RightUpdate<AB, Tangent<Rotation<3>, double, B>>);
		auto check = []<class Family>()
		{
			using X = Tangent<Family, double>;
			using G = Group<Family, double>;
			auto x = *X::basis(0);
			if constexpr (Family::affine)
				x[3] = .5;
			auto p = G::identity();
			for (unsigned j = 0; j < 8; ++j)
				p = od::group_step<Side::right>(p, x, .125).value();
			auto expected = series::exponential(hat(x));
			if (!expected || series::norm_one(p.matrix() - *expected) > 1.e-12)
				return false;
			auto error = [&](int n)
			{
				auto q = G::identity();
				double h = 1. / n;
				for (int j = 0; j < n; ++j)
					q = od::group_midpoint<Side::left>(q, j * h, h,
					                                   [&](double t, const auto&)
					                                   {
														   return x * (3 * t * t);
													   })
					        .value();
				return series::norm_one(q.matrix() - p.matrix());
			};
			double ratio = error(8) / error(16);
			return ratio > 3.9 && ratio < 4.1;
		};
		auto axis = *Tangent<Cover<3>, double>::basis(2);
		auto g = Spin<3, double>::identity();
		for (int i = 0; i < 16; ++i)
			g = od::group_step<Side::left>(g, axis, std::numbers::pi / 8).value();
		auto q = g.representative().raw();
		auto initial = lie::exp(*Tangent<Cover<3>, double>::basis(0)).value();
		auto left = od::group_step<Side::left>(initial, axis, 1.).value(),
			 right = od::group_step<Side::right>(initial, axis, 1.).value();
		return series::norm_one(left.matrix() - right.matrix()) > .1 && std::abs(q.real() + 1) < 1e-13 &&
		       std::abs(linalg::norm(q) - 1) < 1e-14 &&
		       series::norm_one(g.matrix() - Spin<3, double>::identity().matrix()) < 1.e-12 &&
		       check.template operator()<Rotation<3>>() && check.template operator()<Motion<3>>() &&
		       check.template operator()<Cover<2>>() && check.template operator()<Cover<3>>() &&
		       check.template operator()<Cover<4>>();
	}
} // namespace
auto ode() -> bool
{
	return linear_cases() && group_cases() && event_cases() && mechanical_cases() && adaptive_cases();
}
