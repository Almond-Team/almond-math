#pragma once
#include "almond/math/gs/motion.hpp"
#include "almond/math/gs/parameter_derivatives.hpp"
#include "almond/math/lie/jacobian.hpp"

namespace almond::math::gs
{
	enum class WindowDerivative
	{
		full,
		frozen
	};
	template <class T, class F = void>
	struct TwistVariation
	{
		using Twist = geometry::RigidTangent<T, F>;
		T seconds{}, epoch{}, log_duration{};
		linalg::Vec3<T, F> pivot{};
		Twist base{};
		std::array<Twist, 3> residual{};
		std::array<T, 5> quartic{};
	};
	template <class T, class F = void>
	struct MovingVariation
	{
		GeometryVariation<T, F> geometry{};
		T visibility{};
	};

	/// Frechet derivative of exp in homogeneous coordinates, including the derivative of translation.
	template <class T, class F>
	auto motion_jvp(const Geometry<T, F>& g, const TwistMotion<T, F>& m, T seconds, const TwistVariation<T, F>& d,
	                WindowDerivative window = WindowDerivative::full)
		-> std::expected<MovingVariation<T, F>, NumericError>
	{
		auto pose = pose_at(m, seconds);
		if (!pose)
			return std::unexpected(pose.error());
		MovingVariation<T, F> out{};
		if (m.profile == TwistModel::static_pose)
			return out;
		auto [a, v] = m.base;
		auto [da, dv] = d.base;
		const T t = seconds - m.epoch, dt = d.seconds - d.epoch;
		if (m.profile != TwistModel::constant)
		{
			const T sigma = std::exp(m.log_duration), x = t / sigma;
			const T raw = T(.5) + T(.25) * x;
			if (raw == 0 || raw == 1 || sigma == T(1e-6))
				return std::unexpected(NumericError::branch_cut);
			const T u = std::clamp(raw, T(0), T(1)), h = 1 - u;
			const T du =
				window == WindowDerivative::full && raw > 0 && raw < 1 ? T(.25) * (dt / sigma - x * d.log_duration) : 0;
			const std::array<T, 3> b{h * h, 2 * u * h, u * u}, db{-2 * h * du, 2 * (h - u) * du, 2 * u * du};
			for (size_t i = 0; i < 3; i++)
			{
				a = a + scale(m.residual[i].angular, b[i]);
				v = v + scale(m.residual[i].linear, b[i]);
				da = da + scale(d.residual[i].angular, b[i]) + scale(m.residual[i].angular, db[i]);
				dv = dv + scale(d.residual[i].linear, b[i]) + scale(m.residual[i].linear, db[i]);
			}
			T n = linalg::dot(a, a), dn = 2 * linalg::dot(a, da);
			if (m.profile == TwistModel::axial_quartic || n >= T(1e-8))
			{
				T q = linalg::dot(a, v), dq = linalg::dot(da, v) + linalg::dot(a, dv);
				if (m.profile == TwistModel::axial_quartic)
				{
					q = dq = 0;
					for (size_t i = 0; i < 3; ++i)
						for (size_t j = 0; j < 3; ++j)
						{
							q += b[i] * b[j] * m.quartic[i + j];
							dq += b[i] * b[j] * d.quartic[i + j] + (db[i] * b[j] + b[i] * db[j]) * m.quartic[i + j];
						}
					if (n == T(1e-24))
						return std::unexpected(NumericError::branch_cut);
					if (n < T(1e-24))
					{
						n = T(1e-24);
						dn = 0;
					}
				}
				else if (n == T(1e-8))
					return std::unexpected(NumericError::branch_cut);
				dv = scale(da, q / n) + scale(a, (dq - dn * (q / n)) / n);
				v = scale(a, q / n);
			}
			T s = std::max(T(1e-6), sigma);
			if (pose->visibility)
				out.visibility = -pose->visibility * (t / s) * (dt / s - (sigma == s ? t / s * d.log_duration : T{}));
		}
		da = scale(da, t) + scale(a, dt);
		dv = scale(dv, t) + scale(v, dt);
		a = scale(a, t);
		v = scale(v, t);
		if (m.profile != TwistModel::constant)
		{
			for (size_t i = 0; i < 3; i++)
			{
				if (std::abs(a[i]) == T(1e4) || std::abs(v[i]) == T(1e4))
					return std::unexpected(NumericError::branch_cut);
				if (std::abs(a[i]) > T(1e4))
				{
					a[i] = std::copysign(T(1e4), a[i]);
					da[i] = 0;
				}
				if (std::abs(v[i]) > T(1e4))
				{
					v[i] = std::copysign(T(1e4), v[i]);
					dv[i] = 0;
				}
			}
		}
		auto hat = [](const auto& w, const auto& u)
		{
			linalg::Mat<4, 4, T> x{};
			for (size_t i = 0; i < 3; i++)
			{
				x((i + 2) % 3, (i + 1) % 3) = w[i];
				x((i + 1) % 3, (i + 2) % 3) = -w[i];
				x(i, 3) = u[i];
			}
			return x;
		};
		auto dx = lie::series::exp_derivative(hat(a, v), hat(da, dv));
		if (!dx)
			return std::unexpected(dx.error());
		typename Geometry<T, F>::Factor dr{};
		auto dp = d.pivot - linalg::apply(pose->map.linear, d.pivot);
		for (size_t i = 0; i < 3; i++)
		{
			dp[i] += (*dx)(i, 3);
			for (size_t j = 0; j < 3; j++)
				dr(i, j) = (*dx)(i, j);
		}
		out.geometry.center = dp + linalg::apply(dr, (g.center - m.pivot).coordinates());
		out.geometry.factor = linalg::compose(dr, g.factor);
		if (!detail::finite(out.geometry.center) || !detail::finite(out.geometry.factor) ||
		    !std::isfinite(out.visibility))
			return std::unexpected(NumericError::non_finite);
		return out;
	}

	/// Small fixed-dimensional transpose, skips inactive profile parameters.
	template <class T, class F>
	auto motion_vjp(const Geometry<T, F>& g, const TwistMotion<T, F>& m, T seconds, const MovingVariation<T, F>& seed,
	                WindowDerivative window = WindowDerivative::full)
		-> std::expected<TwistVariation<T, F>, NumericError>
	{
		TwistVariation<T, F> d{}, out{};
		std::optional<NumericError> failure;
		auto component = [&](T& input, T& dest)
		{
			if (failure)
				return;
			input = 1;
			auto y = motion_jvp(g, m, seconds, d, window);
			input = 0;
			if (!y)
			{
				failure = y.error();
				return;
			}
			dest = linalg::dot(y->geometry.center, seed.geometry.center) + y->visibility * seed.visibility;
			for (size_t i = 0; i < 3; i++)
				for (size_t j = 0; j < 3; j++)
					dest += y->geometry.factor(i, j) * seed.geometry.factor(i, j);
			if (!std::isfinite(dest))
				failure = NumericError::out_of_range;
		};
		auto vector = [&](auto& x, auto& y)
		{
			for (size_t i = 0; i < 3; i++)
				component(x[i], y[i]);
		};
		auto twist = [&](auto& x, auto& y)
		{
			vector(x.angular, y.angular);
			vector(x.linear, y.linear);
		};
		component(d.seconds, out.seconds);
		component(d.epoch, out.epoch);
		vector(d.pivot, out.pivot);
		twist(d.base, out.base);
		if (m.profile == TwistModel::trigs || m.profile == TwistModel::axial_quartic)
		{
			component(d.log_duration, out.log_duration);
			for (size_t i = 0; i < 3; i++)
				twist(d.residual[i], out.residual[i]);
			if (m.profile == TwistModel::axial_quartic)
				for (size_t i = 0; i < 5; i++)
					component(d.quartic[i], out.quartic[i]);
		}
		if (failure)
			return std::unexpected(*failure);
		return out;
	}

	/// The delta curve shares the original clock and, for spline controls, knots and rational weights.
	template <class T, class F>
	auto trajectory_jvp(const Trajectory<T, F>& curve, T seconds, T dt, T origin_delta, T scale_delta,
	                    const Trajectory<T, F>& delta) -> std::expected<linalg::Vec3<T, F>, NumericError>
	{
		if (delta.origin != curve.origin || delta.seconds_per_unit != curve.seconds_per_unit)
			return std::unexpected(NumericError::invalid_argument);
		auto x = curve(seconds), dx = delta(seconds);
		if (!x || !dx)
			return std::unexpected(!x ? x.error() : dx.error());
		auto result =
			dx->offset +
			scale(x->velocity, dt - origin_delta - (seconds - curve.origin) / curve.seconds_per_unit * scale_delta);
		if (!detail::finite(result))
			return std::unexpected(NumericError::non_finite);
		return result;
	}
} // namespace almond::math::gs
