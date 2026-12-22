#include "almond/math/calculus/forward.hpp"
#include "almond/math/calculus/smooth.hpp"
#include "almond/math/gs/coverage_derivatives.hpp"
#include "almond/math/gs/projection_derivatives.hpp"
#include "almond/math/gs/surfel_derivatives.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using namespace almond::math::geometry;
	using F = frame::View;
	using P = Point<double, F>;
	using D = Direction<double, F>;
	using V = Displacement<double, F>;
	using G = Geometry<double, F>;
	using DG = GeometryVariation<double, F>;
	using DC = ScreenCovariance<double>;
	using DS = ScreenVariation<double>;
	using ShapeMatrix = G::Factor;
	constexpr ClipConvention convention{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
	constexpr Viewport<double> viewport{10, 20, 4, 4, ScreenY::down};
	constexpr CameraIntrinsics<double> camera{2, 4, 1, 2, 4, 4, ScreenY::down, PixelCenters::half_integer};
	auto vec(double x, double y, double z)
	{
		return linalg::make_vec<double, F>(x, y, z);
	}
	const G splat{P{vec(2, -1, 4)}, linalg::diagonal(vec(2, 1, 4))};
	const DG dg{vec(.1, -.2, .3), []()
	            {
					auto m = linalg::diagonal(vec(.7, -.5, .4));
					m(0, 1) = .3;
					m(2, 0) = -.9;
					return m;
				}()};
	const DS seed{.3, -1.7, {.8, -.4, .15}};
	auto close(double x, double y, double tol = 3e-12)
	{
		return std::abs(x - y) < tol * std::max(1., std::abs(y));
	}
	auto numerical(const auto& fn)
	{
		constexpr double h = 1e-5;
		return (fn(h) - fn(-h)) / (2 * h);
	}
	auto matrix_pair(const ShapeMatrix& x, const ShapeMatrix& y)
	{
		double value{};
		for (std::size_t i = 0; i < 3; i++)
			value += linalg::dot(linalg::column(x, i), linalg::column(y, i));
		return value;
	}
	auto geometry_pair(const DG& x, const DG& y)
	{
		return linalg::dot(x.center, y.center) + matrix_pair(x.factor, y.factor);
	}
	auto screen_pair(DS s)
	{
		return seed.x * s.x + seed.y * s.y + seed.covariance.xx * s.covariance.xx +
		       seed.covariance.xy * s.covariance.xy + seed.covariance.yy * s.covariance.yy;
	}
	auto displaced(double t)
	{
		return G{splat.center + V{scale(dg.center, t)}, splat.factor + scale(dg.factor, t)};
	}

	auto activation() -> bool
	{
		using AD = ActivationAD<double, F>;
		const AD::Input delta{vec(.1, .2, -.4), vec(.2, -.3, .7), {.4, -.2, -.1, .6}, .8};
		const AD::Output g{dg, .3};
		for (auto order : {QuaternionOrder::wxyz, QuaternionOrder::xyzw})
		{
			Parameters<double, F> raw{P{vec(.2, -.4, 1)}, vec(.1, -.2, .3), {2, .2, -.1, .5}, .6, order};
			const auto model = AD::prepare(raw).value();
			const auto output = model.jvp(delta).value();
			const auto input = model.vjp(g).value();
			const double j = geometry_pair(output.geometry, g.geometry) + output.alpha * g.alpha;
			double v = linalg::dot(input.center, delta.center) + linalg::dot(input.log_scale, delta.log_scale) +
			           input.logit * delta.logit;
			for (int i = 0; i < 4; i++)
				v += input.quaternion[i] * delta.quaternion[i];
			const auto eval = [&](double t)
			{
				auto q = raw;
				q.center = q.center + V{scale(delta.center, t)};
				q.log_scale = q.log_scale + scale(delta.log_scale, t);
				q.logit += t * delta.logit;
				for (int i = 0; i < 4; i++)
					q.quaternion[i] += t * delta.quaternion[i];
				const auto p = activate(q).value();
				const auto result = p.geometry_value();
				return geometry_pair({result.center.coordinates(), result.factor}, g.geometry) + p.alpha * g.alpha;
			};
			if (!close(v, j) || !close(j, numerical(eval), 2e-9))
				return false;
			AD::Input radial{};
			radial.quaternion = raw.quaternion;
			if (linalg::frobenius_norm(model.jvp(radial)->geometry.factor) > 1e-12)
				return false;
			const auto reference = calculus::jvp(
				[](auto t)
				{
					return decltype(t){1.} / (1. + exp(-t));
				},
				calculus::at(raw.logit), calculus::along(delta.logit));
			if (!close(reference.derivative, output.alpha))
				return false;
			raw.quaternion = {};
			if (AD::prepare(raw))
				return false;
		}
		return true;
	}

	auto pose_and_covariance() -> bool
	{
		const PoseVariation<double, F> twist{vec(.1, .2, -.3), vec(.2, -.1, .3)};
		auto j = left_pose_jvp(splat, twist);
		auto g = left_pose_vjp(splat, dg);
		auto value = [&](double t)
		{
			auto rotation =
				linalg::UnitQuat<double, F>::from_axis_angle(twist.angular, t * linalg::length(twist.angular)).value();
			auto r = linalg::to_matrix(rotation);
			return geometry_pair(dg, {linalg::apply(r, splat.center.coordinates()) + scale(twist.translation, t),
			                          linalg::compose(r, splat.factor)});
		};
		if (!close(geometry_pair(j, dg),
		           linalg::dot(twist.angular, g.angular) + linalg::dot(twist.translation, g.translation)) ||
		    !close(geometry_pair(j, dg), numerical(value), 2e-9))
			return false;
		auto full = dg.factor;
		full(0, 1) = 3;
		full(1, 0) = -1;
		const auto packed = symmetric_pack_vjp(full);
		if (packed.at({1}) != 2)
			return false;
		const auto variation = covariance_jvp(splat.factor, dg.factor);
		const auto adjoint = covariance_vjp(splat.factor, packed);
		double lhs{};
		for (std::size_t i = 0; i < 6; i++)
			lhs += variation.at({i}) * packed.at({i});
		auto covariance = [&](double t)
		{
			auto b = displaced(t).factor;
			return matrix_pair(full, linalg::compose(b, linalg::transpose(b)));
		};
		return close(lhs, matrix_pair(adjoint, dg.factor)) && close(lhs, numerical(covariance), 1e-9);
	}

	auto screen() -> bool
	{
		using AD = EwaAD<double, convention, F>;
		const AD model = AD::calibrated(camera, 3., 6., splat, viewport).value();
		const AD::Input dx{dg, {.3, .4, .7, -.1}};
		const auto out = model.jvp(dx).value();
		const auto g = model.vjp(seed).value();
		double v = geometry_pair(g.geometry, dx.geometry);
		for (int i = 0; i < 4; i++)
			v += g.calibration[i] * dx.calibration[i];
		auto eval = [&](double t)
		{
			auto k = camera;
			k.fx += t * dx.calibration[0];
			k.fy += t * dx.calibration[1];
			k.cx += t * dx.calibration[2];
			k.cy += t * dx.calibration[3];
			const auto p = ewa(perspective_intrinsics<convention>(k, 3., 6.).value(), displaced(t), viewport).value();
			return screen_pair({p.x, p.y, *p.covariance});
		};
		if (!close(v, screen_pair(out)) || !close(v, numerical(eval), 4e-9))
			return false;
		const auto fixed =
			AD::prepare(perspective_intrinsics<convention>(camera, 3., 6.).value(), splat, viewport).value();
		if (fixed.jvp(dx))
			return false;
		const auto point = fixed.jvp({{vec(1, 0, 1), {}}, {}}).value();
		auto xy = calculus::jvp(
			[](auto x, auto y, auto z)
			{
				// Jxz=-2x/z² and Jyz=4y/z², with camera-space z variance 16.
				return -128. * x * y / (z * z * z * z);
			},
			calculus::at(2., -1., 4.), calculus::along(1., 0., 1.));
		return close(point.covariance.xy, xy.derivative) && close(point.covariance.xy, -.5);
	}

	auto sigma() -> bool
	{
		using Probe = SigmaProbe<double, F>;
		const auto camera_probe = [](P p) -> std::expected<Probe, NumericError>
		{
			const auto& xyz = p.coordinates();
			const double x = xyz[0], y = xyz[1], z = xyz[2];
			Probe q{{x + .1 * x * y, y + .2 * z * z}, {}};
			q.jacobian(0, 0) = 1 + .1 * y;
			q.jacobian(0, 1) = .1 * x;
			q.jacobian(1, 1) = 1;
			q.jacobian(1, 2) = .4 * z;
			return q;
		};
		const SigmaParameters<double> policy{.85, 2, .1, 360};
		const auto ad = SigmaAD<double, F>::prepare(splat, camera_probe, policy).value();
		auto primal = [&](double t)
		{
			auto result = project_sigma(
							  displaced(t),
							  [&](P p) -> std::expected<ScreenSample<double>, NumericError>
							  {
								  return camera_probe(p)->pixel;
							  },
							  policy)
			                  .value();
			return screen_pair({result.x, result.y, result.covariance});
		};
		auto lhs = screen_pair(ad.jvp(dg).value());
		return close(lhs, geometry_pair(dg, ad.vjp(seed).value())) && close(lhs, numerical(primal), 2e-8);
	}

	auto coverage() -> bool
	{
		const DC c{2, 1, 2};
		const CoverageVariation<double> d{{.5, .1, -.4}, .2, .3, -.25, .1};
		const auto q = make_conic(c).value();
		const Conic<double> s{.2, -.5, .6};
		const auto adj = conic_vjp(q, s);
		const auto j = conic_jvp(q, d.covariance);
		const auto pair = [](auto a, auto b)
		{
			return a.xx * b.xx + a.xy * b.xy + a.yy * b.yy;
		};
		if (!close(pair(j, s), pair(d.covariance, adj)))
			return false;
		using AD = CoverageAD<double>;
		for (auto filter :
		     {ScreenFilter::original, ScreenFilter::dilate, ScreenFilter::compensated, ScreenFilter::minimum_variance})
			for (auto policy :
			     {FilterDerivative::full, FilterDerivative::fixed_epsilon, FilterDerivative::fixed_epsilon_and_gain})
			{
				auto model = AD::prepare(c, .2, .3, .8, filter, 1.5, policy).value();
				const auto g = model.vjp(.75);
				const auto f = [&](double t)
				{
					const DC cov{c.xx + t * d.covariance.xx, c.xy + t * d.covariance.xy, c.yy + t * d.covariance.yy};
					const auto result =
						filter_screen(cov, filter, 1.5 + (policy == FilterDerivative::full ? t * d.epsilon : 0))
							.value();
					const double scale = policy == FilterDerivative::fixed_epsilon_and_gain ?
					                         filter_screen(c, filter, 1.5)->peak_scale :
					                         result.peak_scale;
					return weight(make_conic(result.covariance).value(), .2 + t * d.dx, .3 + t * d.dy,
					              (.8 + t * d.peak) * scale);
				};
				if (!close(model.value(), f(0)) || !close(model.jvp(d), numerical(f), 1e-9) ||
				    !close(.75 * model.jvp(d), pair(d.covariance, g.covariance) + d.dx * g.dx + d.dy * g.dy +
				                                   d.peak * g.peak + d.epsilon * g.epsilon))
					return false;
			}
		const auto branch = AD::prepare(c, 0., 0., 1., ScreenFilter::minimum_variance, 1.);
		return !branch && branch.error() == NumericError::branch_cut;
	}

	auto disk() -> bool
	{
		using AD = SurfelAD<double, F>;
		const Surfel<double, F> s{P{vec(0, 0, 2)}, V{vec(1, 0, 1)}, V{vec(.2, 1, 0)}};
		const ParametricRay<double, F> ray{P{}, D{vec(1. / 3, .1, 1)}};
		const auto model = AD::prepare(s, ray).value();
		const AD::Input v{vec(.2, -.3, .1), vec(.1, .4, .2), vec(.3, -.1, .7), vec(.8, .3, -.1), vec(.02, .01, -.05)};
		const AD::Output w{.5, -.7, .3, .8, -.2, vec(.6, .4, -.8)};
		auto pair = [&](const AD::Output& p)
		{
			return w.u * p.u + w.v * p.v + w.parameter * p.parameter + w.depth * p.depth + w.weight * p.weight +
			       linalg::dot(w.normal, p.normal);
		};
		const auto lhs = pair(model.jvp(v).value());
		const auto g = model.vjp(w).value();
		const double rhs = linalg::dot(g.center, v.center) + linalg::dot(g.a, v.a) + linalg::dot(g.b, v.b) +
		                   linalg::dot(g.origin, v.origin) + linalg::dot(g.direction, v.direction);
		auto primal = [&](double t)
		{
			const Surfel<double, F> disk{s.center + V{scale(v.center, t)}, V{s.a.coordinates() + scale(v.a, t)},
			                             V{s.b.coordinates() + scale(v.b, t)}};
			const ParametricRay<double, F> r{ray.origin + V{scale(v.origin, t)},
			                                 D{ray.direction.coordinates() + scale(v.direction, t)}};
			auto h = intersect_surfel(disk, r).value();
			return pair({h.u, h.v, *h.parameter, *h.depth, h.weight, h.normal.coordinates()});
		};
		const ParametricRay<double, F> parallel{P{}, D{vec(1, 0, 1)}};
		return close(lhs, rhs) && close(lhs, numerical(primal), 1e-8) && !AD::prepare(s, parallel);
	}
} // namespace
auto gs_projection_ad_tests() -> bool
{
	return activation() && pose_and_covariance() && screen() && sigma() && coverage() && disk();
}
