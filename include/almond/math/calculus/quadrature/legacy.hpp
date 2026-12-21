#pragma once
#include <numeric>

#include "almond/math/calculus/chart_nabla.hpp"
#include "almond/math/calculus/quadrature/gauss.hpp"
namespace almond::math::calculus
{
	enum class IntegrationStatus
	{
		converged,
		budget,
		domain,
		invalid,
		roundoff
	};
	template <std::floating_point T>
	struct Quadrature
	{
		T tolerance = std::sqrt(std::numeric_limits<T>::epsilon());
		std::size_t budget = 100000;
	};
	template <class T>
	struct Integral
	{
		T value{}, error{}, tolerance{};
		std::size_t evaluations{};
		IntegrationStatus status = IntegrationStatus::converged;
		explicit operator bool() const
		{
			return status == IntegrationStatus::converged;
		}
	};
	template <std::size_t N, class T = double>
	struct Box
	{
		std::array<T, N> from, to;
	};
	namespace quadrature
	{
		template <std::size_t N, class T, class F>
		auto integrate(Box<N, T> box, Quadrature<T> opt, const F& f)
		{
			Integral<T> r{0, 0, opt.tolerance};
			if (!(opt.tolerance > 0) || !std::isfinite(opt.tolerance))
			{
				r.status = IntegrationStatus::invalid;
				return r;
			}
			auto visit = [&](auto& recurse, Box<N, T> b, T tol, std::size_t depth) -> void
			{
				auto rule = [&](auto& nodes)
				{
					std::array<T, N> p{};
					auto axis = [&](auto& self, std::size_t i) -> T
					{
						if (!r)
							return 0;
						if (i == N)
						{
							if (r.evaluations >= opt.budget)
							{
								r.status = IntegrationStatus::budget;
								return 0;
							}
							++r.evaluations;
							auto v = f(p);
							if (!std::isfinite(v))
								r.status = IntegrationStatus::domain;
							return v;
						}
						T sum{}, half = (b.to[i] - b.from[i]) / 2;
						for (auto [x, w] : nodes)
						{
							p[i] = b.from[i] + half * (1 + x);
							sum += w * self(self, i + 1);
						}
						return sum * half;
					};
					return axis(axis, 0);
				};
				auto low = rule(rule3<T>), high = rule(rule5<T>);
				if (!r)
					return;
				auto err = std::abs(high - low);
				if (!std::isfinite(err))
				{
					r.status = IntegrationStatus::domain;
					return;
				}
				if (err <= tol)
				{
					r.value += high;
					r.error += err;
					return;
				}
				auto i = depth % N;
				auto mid = std::midpoint(b.from[i], b.to[i]);
				if (depth >= 64 || mid == b.from[i] || mid == b.to[i])
				{
					r.status = IntegrationStatus::roundoff;
					return;
				}
				auto left = b;
				left.to[i] = mid;
				b.from[i] = mid;
				recurse(recurse, left, tol / 2, depth + 1);
				if (r)
					recurse(recurse, b, tol / 2, depth + 1);
			};
			try
			{
				visit(visit, box, opt.tolerance, 0);
			}
			catch (const local::Failure&)
			{
				r.status = IntegrationStatus::domain;
			}
			if (!r)
				r.error = std::numeric_limits<T>::infinity();
			return r;
		}

	} // namespace quadrature
} // namespace almond::math::calculus
