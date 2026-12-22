#pragma once

#include "almond/math/calculus/difference.hpp"
#include "almond/math/dynamics/step.hpp"
#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::dynamics
{
	enum class TangentError
	{
		invalid,
		probe,
		kink,
		collapsed,
		non_finite
	};
	enum class Stability
	{
		attracting,
		repelling,
		saddle,
		marginal,
		unknown
	};
	/// Map stability for a fixed point. In higher dimensions use disjoint bounds on all eigenvalues.
	template <size_t N, class T>
	[[nodiscard]] auto stability(const linalg::Mat<N, N, T>& j, T eps = 32 * std::numeric_limits<T>::epsilon())
		-> Stability
	{
		if (!(eps >= 0) || !almond::math::detail::finite(j))
			return Stability::unknown;
		T lo = 0, hi = 0;
		if constexpr (N == 1)
			lo = hi = std::abs(j(0, 0));
		else if constexpr (N == 2)
		{
			T h = (j(0, 0) + j(1, 1)) / 2, det = j(0, 0) * j(1, 1) - j(1, 0) * j(0, 1), d = h * h - det;
			if (d < 0)
				lo = hi = std::sqrt(det);
			else
			{
				hi = std::abs(h) + std::sqrt(d);
				lo = hi ? std::abs(det) / hi : 0;
			}
		}
		else
		{
			lo = std::numeric_limits<T>::max();
			for (size_t r = 0; r < N; ++r)
			{
				T radius = 0;
				for (size_t k = 0; k < N; ++k)
					if (r != k)
						radius += std::abs(j(r, k));
				lo = std::min(lo, std::abs(j(r, r)) - radius);
				hi = std::max(hi, std::abs(j(r, r)) + radius);
			}
			if (lo <= 1 + eps && hi >= 1 - eps)
				return Stability::unknown;
		}
		if (!std::isfinite(lo + hi))
			return Stability::unknown;
		if (hi < 1 - eps)
			return Stability::attracting;
		if (lo > 1 + eps)
			return Stability::repelling;
		if (lo < 1 - eps && hi > 1 + eps)
			return Stability::saddle;
		return Stability::marginal;
	}
	template <class T, size_t N>
	[[nodiscard]] auto local_jacobian(const auto& map, const linalg::Vec<T, N>& x, T h, T slope_tolerance)
		-> std::expected<linalg::Mat<N, N, T>, TangentError>
	{
		if (!(slope_tolerance >= 0))
			return std::unexpected(TangentError::invalid);
		linalg::Mat<N, N, T> j;
		for (size_t k = 0; k < N; ++k)
		{
			linalg::Vec<T, N> e{};
			e[k] = 1;
			auto a = calculus::directional_difference(map, x, e, h, calculus::Stencil::backward);
			auto b = calculus::directional_difference(map, x, e, h, calculus::Stencil::forward);
			if (!a || !b)
				return std::unexpected(TangentError::probe);
			for (size_t r = 0; r < N; ++r)
			{
				if (std::abs((*a)[r] - (*b)[r]) > slope_tolerance)
					return std::unexpected(TangentError::kink);
				j(r, k) = (*a)[r] / 2 + (*b)[r] / 2;
			}
		}
		return j;
	}
	template <class T, size_t N>
	struct Growth
	{
		StepIndex warmup, steps;
		T duration;
		std::array<T, N> rates{};
	};
	template <class T, size_t N>
	[[nodiscard]] auto lyapunov(linalg::Vec<T, N> x, StepIndex burn, StepIndex count, T dt, const auto& map,
	                            const auto& jacobian) -> std::expected<Growth<T, N>, TangentError>
	{
		using V = linalg::Vec<T, N>;
		if (!count || burn > UINT64_MAX - count || !(dt > 0) || !std::isfinite(dt * T(count)))
			return std::unexpected(TangentError::invalid);
		Growth<T, N> report{burn, count, dt * T(count)};
		std::array<V, N> q{};
		for (size_t j = 0; j < N; ++j)
			q[j][j] = 1;
		for (StepIndex i = 0; i < burn + count; ++i)
		{
			if (!almond::math::detail::finite(x))
				return std::unexpected(TangentError::non_finite);
			auto a = jacobian(x, i);
			if (!a)
				return std::unexpected(a.error());
			for (size_t j = 0; j < N; ++j)
			{
				V v{};
				for (size_t k = 0; k < N; ++k)
					for (size_t r = 0; r < N; ++r)
						v[r] += (*a)(r, k) * q[j][k];
				for (int pass = 0; pass < 2; ++pass)
					for (size_t k = 0; k < j; ++k)
						v = v - scale(q[k], linalg::dot(q[k], v));
				T norm = linalg::length(v);
				if (!std::isfinite(norm))
					return std::unexpected(TangentError::non_finite);
				if (!(norm > 0))
					return std::unexpected(TangentError::collapsed);
				q[j] = scale(v, T(1) / norm);
				if (i >= burn)
					report.rates[j] += std::log(norm);
			}
			x = map(x, i);
		}
		if (!almond::math::detail::finite(x))
			return std::unexpected(TangentError::non_finite);
		for (auto& r : report.rates)
		{
			r /= report.duration;
			if (!std::isfinite(r))
				return std::unexpected(TangentError::non_finite);
		}
		return report;
	}
} // namespace almond::math::dynamics
