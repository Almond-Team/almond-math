#include <cstdio>

#include "almond/math/gs/conditional_ad.hpp"
#include "almond/math/lie/exp.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using namespace almond::math::linalg;

	template <class V>
	auto inner(const Element<V, double>& a, const Element<V, double>& b) -> double
	{
		double sum{};
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			sum += detail::coordinate(a, i) * detail::coordinate(b, i);
		return sum;
	}
	template <class X, class U>
	auto pairing(const ConditionalVariation<X, U, double>& a, const ConditionalVariation<X, U, double>& b)
	{
		const auto& x = a.blocks;
		const auto& y = b.blocks;
		return inner(x.mean_x, y.mean_x) + inner(x.mean_u, y.mean_u) + inner(x.xx, y.xx) + inner(x.xu, y.xu) +
		       inner(x.uu, y.uu) + inner(a.observation, b.observation) + a.alpha * b.alpha + a.lambda_t * b.lambda_t +
		       a.lambda_d * b.lambda_d + a.lambda_opa * b.lambda_opa;
	}
	auto output_pair(const auto& a, const auto& b)
	{
		return inner(a.mean, b.mean) + inner(a.covariance, b.covariance) + a.alpha * b.alpha + a.log_peak * b.log_peak +
		       a.log_weight * b.log_weight + a.time_weight * b.time_weight + a.direction_weight * b.direction_weight;
	}
	template <class U>
	auto check_model(ConditionOrder order, OpacityPolicy<double> policy) -> bool
	{
		using A = ConditionalAD<double, void, U>;
		using X = typename A::X;
		using Joint = DirectSum<X, U>;
		constexpr auto count = space_traits<U>::dimension;
		auto f = identity<Joint, double>();
		LinearMap<Joint, Joint, double> df{};
		for (std::size_t i = 0; i < count + 3; ++i)
			for (std::size_t j = 0; j <= i; ++j)
			{
				f(i, j) += .05 * double(i + 1) / (1. + double(j));
				df(i, j) = std::sin(double(i + 2 * j + 1)) * .2;
			}
		typename A::Observation u{};
		Element<Joint, double> mean{};
		auto v = typename A::Input{};
		for (std::size_t i = 0; i < count; ++i)
		{
			u[i] = double(i + 1) * .52;
			v.observation[i] = .4 - .2 * double(i);
			v.blocks.mean_u[i] = .23 + .01 * double(i);
			mean[3 + i] = .1 * double(i + 1);
		}
		v.blocks.mean_x = make_vec(.2, .3, -.4);
		v.alpha = .35;
		v.lambda_opa = -.2;
		v.lambda_t = .23;
		v.lambda_d = -.4;
		const auto form_variation = joint_factor_jvp(f, df);
		if (!form_variation)
			return false;
		v.blocks.xx = form_variation->xx;
		v.blocks.xu = form_variation->xu;
		v.blocks.uu = form_variation->uu;
		auto at = [&](double h)
		{
			auto factor = f + df * h;
			auto b = A::Blocks::from_joint(mean + v.blocks.mean() * h, compose(factor, transpose(factor)));
			auto p = policy;
			p.lambda_opa += v.lambda_opa * h;
			p.lambda_t += v.lambda_t * h;
			p.lambda_d += v.lambda_d * h;
			return A::prepare(*b, u + v.observation * h, .6 + v.alpha * h, p, order);
		};
		auto model = at(0);
		constexpr double h = 1e-5;
		auto lo = at(-h), hi = at(h);
		if (!model || !lo || !hi)
			return false;
		auto direction = model->jvp(v);
		if (!direction)
			return false;
		typename A::Output seed{};
		seed.mean = make_vec(1., -.7, -.4);
		seed.covariance(0, 0) = .7;
		seed.covariance(0, 2) = .2;
		seed.covariance(2, 0) = -.6;
		seed.covariance(1, 2) = 1.2;
		seed.alpha = -.53;
		seed.log_weight = .2;
		seed.log_peak = -.7;
		seed.time_weight = .6;
		seed.direction_weight = .8;
		auto adjoint = model->vjp(seed);
		if (!adjoint)
			return false;
		const auto left = output_pair(*direction, seed), right = pairing(v, *adjoint);
		const auto numeric = (output_pair(hi->sample(), seed) - output_pair(lo->sample(), seed)) / (2 * h);
		if (std::abs(left - right) > 2e-11 || std::abs(left - numeric) > 1e-8)
		{
			std::fprintf(stderr, "Conditional AD %zu left %.12g right %.12g numeric %.12g\n", count, left, right,
			             numeric);
			return false;
		}
		auto gf = joint_factor_vjp(f, adjoint->blocks);
		typename A::Input fonly{};
		fonly.blocks = *form_variation;
		if (std::abs(inner(gf, df) - pairing(fonly, *adjoint)) > 1e-11)
			return false;
		if constexpr (A::has_view)
		{
			typename A::Input radial{};
			radial.observation = u;
			if constexpr (A::has_time)
				radial.observation[0] = 0;
			auto y = model->jvp(radial);
			if (!y || length(y->mean) > 1e-12 || std::abs(y->alpha) > 1e-12 || std::abs(y->log_peak) > 1e-12)
				return false;
			auto invalid = A::prepare(*A::Blocks::from_joint(mean, compose(f, transpose(f))), {});
			if (invalid)
				return false;
		}
		if constexpr (A::combined)
		{
			auto other = A::prepare(*A::Blocks::from_joint(mean, compose(f, transpose(f))), u, .6, policy);
			auto dy = other->jvp(v);
			if (length(dy->mean - direction->mean) > 1e-12 ||
			    frobenius_norm(dy->covariance - direction->covariance) > 1e-11 ||
			    std::abs(dy->log_weight - direction->log_weight) > 1e-12 ||
			    std::abs(dy->alpha - direction->alpha) > 1e-12)
				return false;
		}
		return true;
	}

	template <class U>
	auto rotate_together() -> bool
	{
		using A = ConditionalAD<double, void, U>;
		using X = typename A::X;
		typename A::Blocks b{};
		b.xx = identity<X, double>();
		b.xx(0, 0) = 2;
		b.uu = identity<U, double>();
		b.mean_x = make_vec(.7, .1, -.4);
		typename A::Observation raw{};
		raw[0] = .5;
		if constexpr (A::has_view)
		{
			b.mean_u[A::has_time] = .15;
			b.xu(0, A::has_time) = .42;
			raw[1 + A::has_time] = .8;
		}
		if constexpr (A::has_time)
			b.xu(1, 0) = .23;
		auto ad = A::prepare(b, raw, .7);
		if (!ad)
			return false;
		auto generator = Givens<X, double>::make(0, 1, 0)->generator();
		LinearMap<U, U, double> angular;
		if constexpr (A::has_view)
		{
			angular(A::has_time, 1 + A::has_time) = -1;
			angular(1 + A::has_time, A::has_time) = 1;
		}
		typename A::Input change{};
		change.blocks.mean_x = apply(generator, b.mean_x);
		change.blocks.mean_u = apply(angular, b.mean_u);
		change.blocks.xx = compose(generator, b.xx) - compose(b.xx, generator);
		change.blocks.xu = compose(generator, b.xu) - compose(b.xu, angular);
		change.observation = apply(angular, raw);
		auto out = ad->jvp(change);
		const auto& value = ad->sample();
		return out && length(out->mean - apply(generator, value.mean)) < 1e-12 && std::abs(out->alpha) < 1e-12 &&
		       frobenius_norm(out->covariance - compose(generator, value.covariance) +
		                      compose(value.covariance, generator)) < 1e-12;
	}
	auto blocks_pair(const auto& a, const auto& b) -> double
	{
		return inner(a.mean_x, b.mean_x) + inner(a.mean_u, b.mean_u) + inner(a.xx, b.xx) + inner(a.xu, b.xu) +
		       inner(a.uu, b.uu);
	}
	auto spin_case() -> bool
	{
		using A = Spin4ShapeAD<double>;
		A::Tangent turn{};
		for (std::size_t i = 0; i < 6; ++i)
			turn[i] = double(i + 1) / 17.;
		const auto start = lie::exp(turn * .7)->representative();
		auto scales = make_vec(1., .75, 2., .4), change = make_vec(.1, .2, -.4, .15);
		auto ad = A::prepare(start, scales);
		auto d = ad->jvp(turn, change);
		A::Blocks seed{};
		seed.xx(1, 2) = .8;
		seed.xx(0, 0) = .7;
		seed.uu(0, 0) = .9;
		seed.xu(0, 0) = .4;
		seed.xu(2, 0) = -.6;
		auto bar = ad->vjp(seed);
		auto opposite = A::prepare(start.opposite(), scales)->jvp(turn, change);
		if (!d || !bar || !opposite)
			return false;
		auto at = [&](double h)
		{
			auto r = spin::compose(lie::exp(turn * h)->representative(), start).matrix();
			auto f = compose(r, diagonal(scales + change * h));
			A::Matrix cov;
			cov.coefficients() = compose(f, transpose(f)).coefficients();
			return blocks_pair(*A::Blocks::from_joint({}, cov), seed);
		};
		const auto tangent = blocks_pair(*d, seed);
		return std::abs(tangent - (at(1e-5) - at(-1e-5)) / 2e-5) < 1e-8 &&
		       std::abs(tangent - blocks_pair(*opposite, seed)) < 1e-12 &&
		       std::abs(tangent - lie::pair(bar->rotation, turn) - inner(bar->scales, change)) < 1e-12;
	}
	auto refinement_case(DiagonalUpdate mode) -> bool
	{
		using G = Gaussian7D<double>;
		using R = RefinementAD<G::X, G::U, double>;
		auto f = identity<G::Joint, double>();
		R::Residual update{}, delta{};
		update.diagonal = delta.diagonal = mode;
		G::Blocks base{}, direction{}, seed{};
		for (std::size_t i = 0, k = 0; i < 7; ++i)
		{
			delta.mean_delta[i] = -.3 * double(i);
			for (std::size_t j = 0; j <= i; ++j, ++k)
			{
				update.lower_delta[k] = .13 * std::sin(double(k + 1));
				delta.lower_delta[k] = .24 * std::cos(double(k + 2));
				f(i, j) += .1 * std::cos(double(i + 2 * j));
			}
		}
		base = *G::Blocks::from_joint({}, compose(f, transpose(f)));
		seed.xx(1, 0) = -.9;
		seed.xu(0, 1) = .3;
		seed.xu(2, 0) = .43;
		seed.mean_x[1] = .9;
		seed.mean_u[3] = -.2;
		seed.uu(0, 0) = -.5;
		seed.uu(1, 0) = .8;
		direction.mean_x[1] = .1;
		direction.mean_u[1] = -.2;
		direction.xx(0, 0) = .35;
		direction.xu(2, 1) = -.2;
		direction.uu(2, 1) = direction.uu(1, 2) = -.6;
		auto ad = R::prepare(base, update);
		if (!ad)
			return false;
		auto output = ad->jvp(direction, delta);
		auto back = ad->vjp(seed);
		if (!output || !back)
			return false;
		auto at = [&](double t)
		{
			auto perturbed = G::Blocks::from_joint(base.mean() + direction.mean() * t,
			                                       base.covariance() + direction.covariance() * t);
			auto v = update;
			v.mean_delta = v.mean_delta + delta.mean_delta * t;
			for (std::size_t k = 0; k < v.lower_delta.size(); ++k)
				v.lower_delta[k] += delta.lower_delta[k] * t;
			return blocks_pair(*refine(*perturbed, v), seed);
		};
		double rhs = blocks_pair(back->original, direction) + inner(back->residual.mean_delta, delta.mean_delta);
		for (std::size_t k = 0; k < delta.lower_delta.size(); ++k)
			rhs += back->residual.lower_delta[k] * delta.lower_delta[k];
		const double lhs = blocks_pair(*output, seed);
		return std::abs(lhs - rhs) < 1e-11 && std::abs(lhs - (at(1e-5) - at(-1e-5)) / 2e-5) < 1e-8;
	}
} // namespace
auto gs_conditional_ad_tests() -> bool
{
	if (!spin_case() || !refinement_case(DiagonalUpdate::logarithmic) || !refinement_case(DiagonalUpdate::additive))
		return false;
	if (!check_model<TimeCondition>(ConditionOrder::joint, {OpacityProfile::temporal, .7}) ||
	    !check_model<ViewCondition<>>(ConditionOrder::joint, {OpacityProfile::directional, 1., 1., .25}) ||
	    !rotate_together<TimeCondition>() || !rotate_together<ViewCondition<>>() ||
	    !rotate_together<TimeViewCondition<>>())
		return false;
	for (auto order : {ConditionOrder::joint, ConditionOrder::time_then_direction, ConditionOrder::direction_then_time})
		for (auto profile : {OpacityProfile::constant, OpacityProfile::exact, OpacityProfile::separate,
		                     OpacityProfile::temporal, OpacityProfile::directional})
			if (!check_model<TimeViewCondition<>>(order, {profile, .75, 1.3, .3}))
				return false;
	return true;
}
