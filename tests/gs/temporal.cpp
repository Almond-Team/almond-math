#include <numeric>

#include "almond/math/gs.hpp"
namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using namespace almond::math::sh;
	using Direction = geometry::Direction<double>;
	using linalg::make_vec;
	bool near_value(double a, double b)
	{
		return std::abs(a - b) < 1e-8 * (1 + std::abs(a));
	}
	bool directional()
	{
		Direction z{make_vec(0., 0., 1.)};
		auto d = Direction{make_vec(.1, .2, .3)};
		std::array<double, 12> c{};
		c[10] = 1.;
		auto f = TimeDomain{TimeBasis::fourier, 0, 2}.weights(0, 3);
		if (!f)
			return false;
		auto a = TemporalSignal{1, c, *f}.evaluate(z);
		if (!a || !near_value(a->rate, std::numbers::pi * std::sqrt(3. / (4 * std::numbers::pi))))
			return false;
		auto ms = TimeDomain{TimeBasis::fourier, 0, 2000}.weights(0, 3);
		if (!ms || !near_value((*ms)[2].rate * 1000, (*f)[2].rate))
			return false;
		std::iota(c.begin(), c.end(), .125);
		for (auto t : {0., .5, 1.})
		{
			auto w = TimeDomain{TimeBasis::cosine, 0, 2}.weights(t, 3);
			if (!w || !near_value((*w)[1].value, 1 - 2 * t))
				return false;
			TemporalSignal signal{1, c, *w};
			auto folded = signal.fold();
			if (!folded)
				return false;
			for (auto dir : {d, z})
			{
				auto exact = Differential<>::make(1, dir, folded->value);
				auto direct = signal.evaluate(dir);
				if (!direct || !exact || !near_value(exact->value(), direct->value))
					return false;
				std::array<double, 12> grad;
				auto dd = make_vec(.1, -.2, .3);
				auto j = signal.jvp(dir, dd, .37, c);
				auto v = signal.vjp(dir, 2., grad);
				if (!j || !v ||
				    !near_value(2 * *j, linalg::dot(dd, v->first) + .37 * v->second +
				                            std::inner_product(c.begin(), c.end(), grad.begin(), 0.)))
					return false;
			}
		}
		auto ones = TimeDomain{}.weights(-30, 1);
		auto one = std::span(c).first(4);
		auto base = Differential<>::make(1, d, one);
		auto same = TemporalSignal{1, one, *ones}.evaluate(d);
		if (!base || !same || same->value != base->value() || same->rate != 0)
			return false;
		constexpr std::array knots{0., 0., .5, 1., 1.};
		TimeDomain local{TimeBasis::spline, 0, 2, 1, knots};
		TimeDomain cheb{TimeBasis::chebyshev, 0, 2};
		auto u = local.weights(.25, 3), v = cheb.weights(.25, 2);
		if (!u || !v || !near_value((*u)[1].value, 1 + (*v)[1].value) || !near_value((*u)[1].rate, (*v)[1].rate))
			return false;
		return !local.weights(1., 3) && local.weights(1., 3, interpolation::Side::left) && !cheb.weights(-.1, 2) &&
		       !local.weights(3., 3) && !TimeDomain{TimeBasis::cosine, 0, 0}.weights(0, 2);
	}
	bool exposure()
	{
		Shutter<double> s{0, 0, .01, true, 2};
		if (s.row(0, 4)->count != 1 || s.row(0, 4)->samples[0].seconds != .01 || s.row(3, 4)->samples[0].seconds != 0 ||
		    s.row(4, 4))
			return false;
		s = {-.5, 1, 0, false, 2};
		auto pixel =
			expose(s, 0, 1,
			       [](double t)
			       {
					   Composition<double> c;
					   for (auto i : {0, 1})
					   {
						   if (!accumulate(c, (i == 0) == (t < 0) ? std::array{1., 0., 0.} : std::array{0., 0., 1.}, 1.,
						                   1. + i))
							   return std::expected<Composition<double>, NumericError>{
								   std::unexpected(NumericError::degenerate)};
					   }
					   return std::expected<Composition<double>, NumericError>{c};
				   });
		if (!pixel || pixel->color != std::array{.5, 0., .5} || pixel->transmittance != 0)
			return false;
		for (auto n : {1u, 2u, 3u, 5u})
		{
			s.order = n;
			auto blank = expose(s, 1, 2,
			                    [](double)
			                    {
									return Composition<double>{};
								});
			if (!blank || !near_value(blank->transmittance, 1))
				return false;
		}
		return true;
	}
	bool camera()
	{
		auto evaluate = [](double t)
		{
			auto omega = make_vec(.1, .2, -.3), vp = make_vec(-.1, .4, .7), vt = make_vec(-.2, .1, .3);
			auto pose = geometry::exp_rigid(geometry::RigidTangent<double, void>{scale(omega, t), {}});
			pose->translation = geometry::Displacement<double>{scale(vt, t)};
			CameraMotion<double> sample{
				t,
				*pose,
				{125. + t, 120. - t, 40., 30. + t, 80, 60, geometry::ScreenY::down, geometry::PixelCenters::half_integer},
				omega,
				vt,
				{1, -1, 0, 1}};
			Geometry<double> g{geometry::Point<double>{make_vec(1., 2., 4.) + scale(vp, t)}};
			Geometry<double>::Factor rate{};
			rate(0, 1) = .3;
			g.factor(0, 1) = .3 * t;
			return screen_motion(sample, g, geometry::Velocity<double>{vp}, rate);
		};
		constexpr double h = 1e-5;
		auto a = evaluate(-h), b = evaluate(h), m = evaluate(0);
		if (!a || !b || !m)
			return false;
		for (size_t i = 0; i < 2; i++)
			if (!near_value((b->pixel[i] - a->pixel[i]) / (2 * h), m->velocity[i]))
				return false;
		return near_value((b->covariance.xy - a->covariance.xy) / (2 * h), m->rate.xy) &&
		       near_value((b->covariance.xx - a->covariance.xx) / (2 * h), m->rate.xx);
	}
} // namespace
bool gs_temporal_tests()
{
	return directional() && exposure() && camera();
}
