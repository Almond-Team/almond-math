#include "almond/math/gs/motion_derivatives.hpp"
namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using linalg::make_vec;
	using P = geometry::Point<double>;
	using Motion = TwistMotion<double>;
	bool near_value(double a, double b)
	{
		return std::abs(a - b) < 2e-8 * (1 + std::abs(a));
	}
	bool motion_test(TwistModel mode, WindowDerivative stop)
	{
		Motion m{};
		m.profile = mode;
		m.base = {make_vec(.3, .4, -.1), make_vec(.5, -.4, 1.)};
		m.residual[1].angular = make_vec(.5, .2, .1);
		m.residual[2].linear = make_vec(.1, .2, -.4);
		m.pivot = P{make_vec(.1, -.4, 1.)};
		m.quartic = {.1, .12, .25, .1, .3};
		Splat<double> s{9};
		s.geometry.center = P{make_vec(.2, .3, 2.)};
		TwistVariation<double> d{};
		d.seconds = 1;
		d.base.linear[1] = .33;
		d.base.angular[2] = .44;
		d.residual[1].angular[2] = .1;
		d.log_duration = -.3;
		d.quartic[2] = .2;
		d.pivot[1] = .4;
		double t = .4;
		auto f = [&](double h)
		{
			auto a = m;
			a.base.angular = a.base.angular + scale(d.base.angular, h);
			a.base.linear = a.base.linear + scale(d.base.linear, h);
			a.pivot = P{a.pivot.coordinates() + scale(d.pivot, h)};
			a.residual[1].angular[2] += .1 * h;
			a.quartic[2] += .2 * h;
			a.log_duration += d.log_duration * h;
			double duration = std::exp(a.log_duration);
			if (stop == WindowDerivative::frozen)
				a.log_duration = std::log((t + h) / t);
			auto x = sample_at(s, t + h, a).value();
			return .7 * x.splat.geometry.center.coordinates()[1] + .3 * x.splat.geometry.factor(1, 2) +
			       (mode == TwistModel::constant ? 1 : std::exp(-.5 * std::pow((t + h) / duration, 2)));
		};
		auto j = motion_jvp(s.geometry, m, t, d, stop);
		MovingVariation<double> seed{};
		seed.geometry.center[1] = .7;
		seed.geometry.factor(1, 2) = .3;
		seed.visibility = 1;
		auto v = motion_vjp(s.geometry, m, t, seed, stop);
		if (!j || !v)
			return false;
		auto direct = .7 * j->geometry.center[1] + .3 * j->geometry.factor(1, 2) + j->visibility;
		auto adj = v->seconds + v->base.linear[1] * .33 + v->base.angular[2] * .44 + .1 * v->residual[1].angular[2] -
		           .3 * v->log_duration + .2 * v->quartic[2] + .4 * v->pivot[1];
		return near_value(direct, (f(1e-5) - f(-1e-5)) / 2e-5) && near_value(direct, adj);
	}
} // namespace
bool gs_motion_ad_tests()
{
	for (auto m : {TwistModel::constant, TwistModel::trigs, TwistModel::axial_quartic})
		for (auto stop : {WindowDerivative::full, WindowDerivative::frozen})
			if (!motion_test(m, stop))
				return false;
	Motion at_boundary;
	at_boundary.profile = TwistModel::trigs;
	if (motion_jvp(Geometry<double>{}, at_boundary, 2., {}))
		return false;
	std::array v{make_vec(0., 0., 0.), make_vec(2., 0., 0.)}, dv{make_vec(0., 0., 0.), make_vec(.5, 0., 0.)};
	auto q = trajectory_jvp(Trajectory<double>{0, 2, v}, 1., 1., .1, .2, Trajectory<double>{0, 2, dv});
	return q && near_value((*q)[0], 1.05);
}
