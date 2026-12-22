#pragma once

#include "almond/math/calculus/ode/integrate.hpp"
#include "almond/math/dynamics/batch.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::dynamics
{
	template <class T = double>
	struct Lorenz
	{
		T sigma = 10, rho = 28, beta = T(8) / 3;
		auto operator()(T, const linalg::Vec3<T>& v) const
		{
			return linalg::make_vec(sigma * (v[1] - v[0]), v[0] * (rho - v[2]) - v[1], v[0] * v[1] - beta * v[2]);
		}
	};
	template <class T = double>
	struct Rossler
	{
		T a = T(.2), b = T(.2), c = T(5.7);
		auto operator()(T, const linalg::Vec3<T>& v) const
		{
			return linalg::make_vec(-v[1] - v[2], v[0] + a * v[1], b + v[2] * (v[0] - c));
		}
	};
	template <class T = double>
	struct Aizawa
	{
		T a = T(.95), b = T(.7), c = T(.6), d = T(3.5), e = T(.25), f = T(.1);
		auto operator()(T, const linalg::Vec3<T>& v) const
		{
			auto x = v[0], y = v[1], z = v[2];
			return linalg::make_vec((z - b) * x - d * y, d * x + (z - b) * y,
			                        c + a * z - z * z * z / 3 - (x * x + y * y) * (1 + e * z) + f * z * x * x * x);
		}
	};
	template <class T = double>
	struct Thomas
	{
		T b = T(.208186);
		auto operator()(T, const linalg::Vec3<T>& v) const
		{
			return linalg::make_vec(std::sin(v[1]) - b * v[0], std::sin(v[2]) - b * v[1], std::sin(v[0]) - b * v[2]);
		}
	};
	template <class T = double>
	struct Chen
	{
		T a = 35, b = 3, c = 28;
		auto operator()(T, const linalg::Vec3<T>& v) const
		{
			return linalg::make_vec(a * (v[1] - v[0]), (c - a) * v[0] - v[0] * v[2] + c * v[1], v[0] * v[1] - b * v[2]);
		}
	};
	template <class T = double>
	struct Duffing
	{
		T damping = T(.2), linear = -1, cubic = 1, force = T(.3), frequency = T(1.2);
		auto operator()(T t, const linalg::Vec2<T>& v) const
		{
			return linalg::make_vec(v[1], force * std::cos(frequency * t) - damping * v[1] - linear * v[0] -
			                                  cubic * v[0] * v[0] * v[0]);
		}
	};
	struct EnsembleReport
	{
		calculus::ode::Status status = calculus::ode::Status::complete;
		size_t accepted{}, rejected{}, evaluations{}, samples{};
		std::optional<std::uint64_t> failed;
	};
	/// Integrator limits apply per observation interval, separately for each seed.
	template <class T, class V>
	[[nodiscard]] auto ensemble(std::span<const Sample<V>> input, T start, std::span<const T> times, const auto& rhs,
	                            calculus::ode::Options<T> options, auto&& output) -> EnsembleReport
	{
		EnsembleReport r;
		auto previous = start;
		for (T t : times)
		{
			if (!(t >= previous) || !std::isfinite(t - start))
			{
				r.status = calculus::ode::Status::invalid;
				return r;
			}
			previous = t;
		}
		for (auto [id, x] : input)
		{
			auto from = start;
			for (T t : times)
			{
				auto step = calculus::ode::integrate(from, t, x, rhs, options);
				r.accepted += step.accepted;
				r.rejected += step.rejected;
				r.evaluations += step.evaluations;
				if (step.status != r.status)
				{
					r.status = step.status;
					r.failed = id;
					return r;
				}
				from = t;
				x = step.value;
				output(id, t, std::as_const(x));
				++r.samples;
			}
		}
		return r;
	}
} // namespace almond::math::dynamics
