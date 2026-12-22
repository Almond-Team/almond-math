#pragma once
#include "almond/math/geometry/rigid_motion.hpp"
#include "almond/math/gs/conditional_spatial.hpp"
#include "almond/math/gs/editing.hpp"
#include "almond/math/gs/surfel.hpp"
#include "almond/math/gs/visibility.hpp"

namespace almond::math::gs
{
	template <class T, class F = void>
	struct Translation
	{
		linalg::Vec3<T, F> offset, velocity;
	};

	template <class T, class F = void>
	struct Trajectory
	{
		using Vec = linalg::Vec3<T, F>;
		T origin{}, seconds_per_unit{1};
		std::span<const Vec> coefficients{};
		const interpolation::BSpline<T, 3, F>* spline{};
		[[nodiscard]] auto operator()(T seconds) const -> std::expected<Translation<T, F>, NumericError>
		{
			if (!(seconds_per_unit > 0) || !std::isfinite(seconds_per_unit) || !std::isfinite(seconds) ||
			    !std::isfinite(origin) || (spline && !coefficients.empty()))
				return std::unexpected(NumericError::invalid_argument);
			auto t = (seconds - origin) / seconds_per_unit;
			Translation<T, F> y{};
			if (spline)
			{
				auto p = spline->evaluate(t), v = spline->evaluate(t, 1);
				if (!p || !v)
					return std::unexpected(!p ? p.error() : v.error());
				y = {*p, *v};
			}
			else
			{
				for (size_t i = coefficients.size(); i > 0; --i)
				{
					y.velocity = scale(y.velocity, t) + y.offset;
					y.offset = scale(y.offset, t) + coefficients[i - 1];
				}
			}
			y.velocity = y.velocity / seconds_per_unit;
			if (!detail::finite(y.offset) || !detail::finite(y.velocity))
				return std::unexpected(NumericError::out_of_range);
			return y;
		}
		// Component-wise interval Horner bound, including extrema between endpoints.
		[[nodiscard]] auto bounds(T first, T last) const -> std::expected<std::array<Vec, 2>, NumericError>
		{
			if (first > last || !(*this)(first) || !(*this)(last))
				return std::unexpected(NumericError::invalid_argument);
			if (spline)
				return spline->control_bounds();
			auto a = (first - origin) / seconds_per_unit, b = (last - origin) / seconds_per_unit;
			Vec lo{}, hi{};
			for (size_t i = coefficients.size(); i > 0; --i)
				for (size_t j = 0; j < 3; ++j)
				{
					auto values = std::array{a * lo[j], b * lo[j], a * hi[j], b * hi[j]};
					lo[j] = std::nextafter(*std::ranges::min_element(values) + coefficients[i - 1][j],
					                       -std::numeric_limits<T>::infinity());
					hi[j] = std::nextafter(*std::ranges::max_element(values) + coefficients[i - 1][j],
					                       std::numeric_limits<T>::infinity());
				}
			if (!detail::finite(lo) || !detail::finite(hi))
				return std::unexpected(NumericError::out_of_range);
			return std::array{lo, hi};
		}
	};

	template <class T, class F = void>
	struct TemporalSample
	{
		Splat<T, F> splat;
		T visibility;
		std::optional<geometry::Velocity<T, F>> velocity;
		[[nodiscard]] auto bake() const -> Splat<T, F>
		{
			auto out = splat;
			out.alpha *= visibility;
			return out;
		}
	};
	template <class T, class F>
	auto sample_at(const Splat<T, F>& source, T time, const Trajectory<T, F>& motion = {}, Visibility<T> life = {})
		-> std::expected<TemporalSample<T, F>, NumericError>
	{
		auto v = life(time);
		auto shift = motion(time);
		if (!v || !shift)
			return std::unexpected(!v ? v.error() : shift.error());
		auto result = source;
		result.geometry.center = source.geometry.center + geometry::Displacement<T, F>{shift->offset};
		if (!detail::finite(result.geometry.center.coordinates()))
			return std::unexpected(NumericError::out_of_range);
		return TemporalSample<T, F>{result, *v, geometry::Velocity<T, F>{shift->velocity}};
	}

	template <class T, class F>
	auto sample_at(const Gaussian4D<T, F>& model, T seconds, std::array<T, 3> rgb = {1, 1, 1})
		-> std::expected<TemporalSample<T, F>, NumericError>
	{
		auto x = model.evaluate(seconds);
		if (!x)
			return std::unexpected(x.error());
		return TemporalSample<T, F>{
			{x->id, conditional_geometry(*x), model.prepared().alpha, rgb}, x->time_weight, model.velocity()};
	}

	enum class TwistModel
	{
		static_pose,
		constant,
		trigs,
		axial_quartic
	};
	template <class T, class F = void>
	struct TwistMotion
	{
		using Twist = geometry::RigidTangent<T, F>;
		TwistModel profile = TwistModel::constant;
		T epoch{}, log_duration{};
		geometry::Point<T, F> pivot{};
		Twist base{};
		std::array<Twist, 3> residual{};
		std::array<T, 5> quartic{};
	};
	template <class T, class F>
	struct MotionPose
	{
		geometry::Affine<T, F> map;
		T visibility;
	};

	template <class T, class F>
	auto pose_at(const TwistMotion<T, F>& m, T time) -> std::expected<MotionPose<T, F>, NumericError>
	{
		if (!std::isfinite(time) || !std::isfinite(m.epoch) || !detail::finite(m.pivot.coordinates()))
			return std::unexpected(NumericError::non_finite);
		using V = VectorSpace<3, F>;
		if (m.profile == TwistModel::static_pose)
			return MotionPose<T, F>{{linalg::identity<V, T>(), {}}, T(1)};
		T dt = time - m.epoch;
		auto [angular, linear] = m.base;
		T weight = 1;
		if (m.profile != TwistModel::constant)
		{
			if (m.profile != TwistModel::trigs && m.profile != TwistModel::axial_quartic)
				return std::unexpected(NumericError::invalid_argument);
			T sigma = std::exp(m.log_duration);
			if (!(sigma > 0) || !std::isfinite(sigma))
				return std::unexpected(NumericError::out_of_range);
			T tau = std::clamp(T(.5) + T(.25) * dt / sigma, T(0), T(1));
			T u = 1 - tau;
			std::array<T, 3> b{u * u, 2 * u * tau, tau * tau};
			for (size_t i = 0; i < 3; i++)
			{
				angular = angular + scale(m.residual[i].angular, b[i]);
				linear = linear + scale(m.residual[i].linear, b[i]);
			}
			T n = linalg::dot(angular, angular);
			if (m.profile == TwistModel::axial_quartic)
			{
				auto [a, c, d, e, f] = m.quartic;
				T q = a * b[0] * b[0] + 2 * c * b[0] * b[1] + d * (b[1] * b[1] + 2 * b[0] * b[2]) +
				      2 * e * b[1] * b[2] + f * b[2] * b[2];
				linear = scale(angular, q / std::max(n, T(1e-24)));
			}
			else if (n >= T(1e-8))
				linear = scale(angular, linalg::dot(angular, linear) / n);
			T z = dt / std::max(T(1e-6), sigma);
			weight = std::exp(-z * z / 2);
		}
		geometry::RigidTangent<T, F> tangent{scale(angular, dt), scale(linear, dt)};
		if (!detail::finite(tangent.angular) || !detail::finite(tangent.linear))
			return std::unexpected(NumericError::out_of_range);
		if (m.profile != TwistModel::constant)
		{
			for (size_t j = 0; j < 3; j++)
			{
				tangent.angular[j] = std::clamp(tangent.angular[j], T(-1e4), T(1e4));
				tangent.linear[j] = std::clamp(tangent.linear[j], T(-1e4), T(1e4));
			}
		}
		auto pose = geometry::exp_rigid(tangent);
		if (!pose)
			return std::unexpected(pose.error());
		auto map = geometry::to_affine(*pose);
		map.translation = geometry::Displacement<T, F>{
			map.translation.coordinates() + (m.pivot.coordinates() - linalg::apply(map.linear, m.pivot.coordinates()))};
		if (!detail::finite(map.translation.coordinates()))
			return std::unexpected(NumericError::out_of_range);
		return MotionPose<T, F>{map, weight};
	}

	template <class T, class F>
	auto sample_at(const Splat<T, F>& source, T time, const TwistMotion<T, F>& m)
		-> std::expected<TemporalSample<T, F>, NumericError>
	{
		auto state = pose_at(m, time);
		if (!state)
			return std::unexpected(state.error());
		auto result = source;
		auto g =
			deform(source.geometry, geometry::transform_point(state->map, source.geometry.center), state->map.linear);
		if (!g)
			return std::unexpected(g.error());
		result.geometry = *g;
		TemporalSample<T, F> sample{result, state->visibility, {}};
		if (m.profile == TwistModel::constant)
			sample.velocity = geometry::Velocity<T, F>{
				m.base.linear + linalg::cross(m.base.angular, (g->center - m.pivot).coordinates())};
		if (m.profile == TwistModel::static_pose)
			sample.velocity = geometry::Velocity<T, F>{};
		return sample;
	}

	template <class T, class F>
	auto sample_at(const Surfel<T, F>& disk, T time, const TwistMotion<T, F>& motion)
		-> std::expected<Surfel<T, F>, NumericError>
	{
		auto state = pose_at(motion, time);
		if (!state)
			return std::unexpected(state.error());
		return transform_surfel(state->map, disk);
	}

	template <class T, class F>
	auto transport_motion(const TwistMotion<T, F>& motion, const geometry::Affine<T, F>& map)
		-> std::expected<TwistMotion<T, F>, NumericError>
	{
		T s = linalg::length(linalg::column(map.linear, 0));
		if (!(s > 0) || !std::isfinite(s))
			return std::unexpected(NumericError::degenerate);
		auto r = linalg::try_rotation(scale(map.linear, T(1) / s));
		if (!r)
			return std::unexpected(r.error());
		auto out = motion;
		out.pivot = geometry::transform_point(map, motion.pivot);
		if (!detail::finite(out.pivot.coordinates()))
			return std::unexpected(NumericError::out_of_range);
		auto carry = [&](auto& t)
		{
			t.angular = linalg::rotate(*r, t.angular);
			t.linear = linalg::apply(map.linear, t.linear);
		};
		carry(out.base);
		for (auto& t : out.residual)
			carry(t);
		for (auto& c : out.quartic)
			c *= s;
		return out;
	}
} // namespace almond::math::gs
