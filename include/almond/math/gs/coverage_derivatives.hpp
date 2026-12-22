#pragma once

#include "almond/math/gs/filtering.hpp"

namespace almond::math::gs
{
	/// Derivative of the inverse on symmetric positive definite 2 x 2 matrices.
	template <typename T>
	[[nodiscard]] auto conic_jvp(Conic<T> q, ScreenCovariance<T> dc) -> Conic<T>
	{
		const auto [a, b, c] = q;
		const auto [u, v, w] = dc;
		return {-(a * a * u + 2 * a * b * v + b * b * w), -(a * b * u + (a * c + b * b) * v + b * c * w),
		        -(b * b * u + 2 * b * c * v + c * c * w)};
	}

	template <typename T>
	[[nodiscard]] auto conic_vjp(Conic<T> q, Conic<T> seed) -> ScreenCovariance<T>
	{
		const auto [a, b, c] = q;
		const auto [u, v, w] = seed;
		return {-(a * a * u + a * b * v + b * b * w), -(2 * a * b * u + (a * c + b * b) * v + 2 * b * c * w),
		        -(b * b * u + b * c * v + c * c * w)};
	}

	enum class FilterDerivative
	{
		full,
		fixed_epsilon,
		fixed_epsilon_and_gain
	};

	template <typename T>
	struct CoverageVariation
	{
		ScreenCovariance<T> covariance{};
		T dx{}, dy{}, peak{}, epsilon{};
	};

	/// Prepare the scalar weight at one offset. No threshold or visibility decision is differentiated.
	template <typename T>
	class CoverageAD
	{
	public:
		using Input = CoverageVariation<T>;
		[[nodiscard]] static auto prepare(ScreenCovariance<T> c, T dx, T dy, T peak,
		                                  ScreenFilter mode = ScreenFilter::original, T epsilon = T{},
		                                  FilterDerivative derivative = FilterDerivative::full)
			-> std::expected<CoverageAD, NumericError>
		{
			if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(peak) || peak < 0)
				return std::unexpected(NumericError::invalid_argument);
			const auto filtered = filter_screen(c, mode, epsilon);
			if (!filtered)
				return std::unexpected(filtered.error());
			const auto inverse = make_conic(filtered->covariance);
			if (!inverse)
				return std::unexpected(inverse.error());
			const auto q = *inverse;
			const T base = weight(q, dx, dy);
			const T response = base * peak * filtered->peak_scale;
			CoverageAD result{};
			result.value_ = response;
			auto& g = result.gradient_;
			g.peak = base * filtered->peak_scale;
			g.dx = -response * (q.xx * dx + q.xy * dy);
			g.dy = -response * (q.xy * dx + q.yy * dy);
			const T k = -response / 2;
			g.covariance = conic_vjp(q, {k * dx * dx, 2 * k * dx * dy, k * dy * dy});
			auto& s = g.covariance;
			if (mode == ScreenFilter::dilate || mode == ScreenFilter::compensated)
			{
				g.epsilon = s.xx + s.yy;
				if (mode == ScreenFilter::compensated && derivative != FilterDerivative::fixed_epsilon_and_gain)
				{
					const auto old = make_conic(c);
					if (!old)
						return std::unexpected(old.error());
					// d log(gain) = (tr(C^-1 dC) - tr(F^-1 dF)) / 2.
					s.xx += response * (old->xx - q.xx) / 2;
					s.xy += response * (old->xy - q.xy);
					s.yy += response * (old->yy - q.yy) / 2;
					g.epsilon -= response * (q.xx + q.yy) / 2;
				}
			}
			if (mode == ScreenFilter::minimum_variance)
			{
				const T m = c.xx / 2 + c.yy / 2, d = (c.xx - c.yy) / 2, r = std::hypot(d, c.xy);
				const T lo = m - r, hi = m + r;
				const T tol = 8 * std::numeric_limits<T>::epsilon() * std::max(hi, epsilon);
				if (std::abs(epsilon - lo) <= tol || std::abs(epsilon - hi) <= tol)
					return std::unexpected(NumericError::branch_cut);
				if (hi < epsilon)
				{
					g.epsilon = s.xx + s.yy;
					s = {};
				}
				else if (lo < epsilon)
				{
					// F = eps I + (hi-eps) (I + [[d,b],[b,-d]] / r) / 2.
					const T nx = d / r, ny = c.xy / r;
					const T diag = s.xx + s.yy, gx = s.xx - s.yy, gy = s.xy, h = nx * gx + ny * gy;
					const T upper = (diag + h) / 2, coeff = (hi - epsilon) / (2 * r);
					const T gd = upper * nx + coeff * (gx - nx * h);
					const T gb = upper * ny + coeff * (gy - ny * h);
					g.epsilon = diag - upper;
					s = {(upper + gd) / 2, gb, (upper - gd) / 2};
				}
			}
			if (derivative != FilterDerivative::full)
				g.epsilon = 0;
			if (!std::isfinite(response) || !std::isfinite(s.xx) || !std::isfinite(s.xy) || !std::isfinite(s.yy) ||
			    !std::isfinite(g.dx) || !std::isfinite(g.dy) || !std::isfinite(g.peak) || !std::isfinite(g.epsilon))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		[[nodiscard]] auto value() const -> T
		{
			return value_;
		}
		[[nodiscard]] auto jvp(const Input& v) const -> T
		{
			const auto& g = gradient_;
			return g.covariance.xx * v.covariance.xx + g.covariance.xy * v.covariance.xy +
			       g.covariance.yy * v.covariance.yy + g.dx * v.dx + g.dy * v.dy + g.peak * v.peak +
			       g.epsilon * v.epsilon;
		}
		[[nodiscard]] auto vjp(T seed) const -> Input
		{
			const auto& g = gradient_;
			const auto [a, b, c] = g.covariance;
			return {{seed * a, seed * b, seed * c}, seed * g.dx, seed * g.dy, seed * g.peak, seed * g.epsilon};
		}

	private:
		CoverageAD() = default;
		T value_{};
		Input gradient_{};
	};
} // namespace almond::math::gs
