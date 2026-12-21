#pragma once
#include "almond/math/calculus/connection.hpp"
#include "almond/math/coordinates/atlas.hpp"
namespace almond::math::calculus
{
	enum class PathStatus
	{
		complete,
		boundary,
		budget,
		accuracy,
		invalid,
		singular,
		non_finite
	};
	template <class T>
	struct PathOptions
	{
		T step = T(0.1), tolerance = std::pow(std::numeric_limits<T>::epsilon(), T(.65));
		std::size_t trials = 4096;
	};
	template <class Op>
	struct Path
	{
		using T = typename Op::T;
		using Vector = Element<typename Op::V, T>;
		typename Op::Point point;
		Vector velocity, transported;
		T parameter{}, error{}, length_drift{};
		PathStatus status = PathStatus::complete;
		std::size_t trials{};
	};
	namespace paths
	{
		template <class T, class State, class RHS>
		auto rk4(T t, const State& y, T h, const RHS& rhs)
		{
			auto add = [&](const State& k, T s)
			{
				return State{y[0] + k[0] * s, y[1] + k[1] * s, y[2] + k[2] * s};
			};
			auto a = rhs(t, y);
			auto b = rhs(t + h / 2, add(a, h / 2));
			auto c = rhs(t + h / 2, add(b, h / 2));
			auto d = rhs(t + h, add(c, h));
			State result = y;
			for (std::size_t i = 0; i < 3; ++i)
				result[i] += (a[i] + (b[i] + c[i]) * T(2) + d[i]) * (h / T(6));
			return result;
		}
		template <class Op, class Curve>
		auto integrate(const Op& op, Path<Op> r, typename Op::T end, PathOptions<typename Op::T> opt,
		               const Curve& curve)
		{
			using T = typename Op::T;
			using V = typename Path<Op>::Vector;
			using State = std::array<V, 3>;
			if (!(opt.step > 0 && opt.tolerance > 0) || !std::isfinite(opt.step + opt.tolerance) ||
			    !std::isfinite(end - r.parameter))
			{
				r.status = PathStatus::invalid;
				return r;
			}
			auto project = [&](T t, State y)
			{
				if constexpr (!std::same_as<Curve, std::nullptr_t>)
				{
					auto [x, v] = curve(t);
					y[0] = x;
					y[1] = v;
				}
				if (!fd::finite(y[0]) || !fd::finite(y[1]) || !fd::finite(y[2]))
					throw local::Failure{NumericError::non_finite};
				if (!coordinates::stencil_domain(op.chart())(y[0], y[0]))
					throw local::Failure{NumericError::out_of_range};
				return y;
			};
			auto rhs = [&](T t, const State& input)
			{
				auto [x, v, w] = project(t, input);
				auto g = christoffel(op, x);
				V dv, dw;
				for (std::size_t i = 0; i < Op::n; ++i)
				{
					if constexpr (std::same_as<Curve, std::nullptr_t>)
						dv -= linalg::apply(g[i], v) * v[i];
					dw -= linalg::apply(g[i], w) * v[i];
				}
				return State{v, dv, dw};
			};
			auto length = [&](const State& y)
			{
				auto g = op.geometry(y[0]);
				auto a = linalg::apply(g.flat, y[2]);
				T s{};
				for (std::size_t i = 0; i < Op::n; ++i)
					s += a[i] * y[2][i];
				if (!(s >= 0) || !std::isfinite(s))
					throw local::Failure{NumericError::non_finite};
				return std::sqrt(s);
			};
			T h = std::copysign(opt.step, end - r.parameter);
			State state{r.point.components(), r.velocity, r.transported};
			T initial{};
			auto classify = [](NumericError e)
			{
				if (e == NumericError::out_of_range || e == NumericError::branch_cut)
					return PathStatus::boundary;
				return e == NumericError::singular ? PathStatus::singular : PathStatus::non_finite;
			};
			try
			{
				state = project(r.parameter, state);
				initial = length(state);
				r.point = *Op::Point::from_components(state[0]);
				r.velocity = state[1];
			}
			catch (const local::Failure& e)
			{
				r.status = classify(e.reason);
				return r;
			}
			r.status = PathStatus::complete;
			while (r.parameter != end)
			{
				if (r.trials >= opt.trials)
				{
					r.status = PathStatus::budget;
					break;
				}
				++r.trials;
				auto t = r.parameter;
				bool last = std::abs(h) >= std::abs(end - t);
				if (last)
					h = end - t;
				if (t + h == t)
				{
					r.status = PathStatus::accuracy;
					break;
				}
				try
				{
					auto full = project(t + h, rk4(t, state, h, rhs));
					auto mid = rk4(t, state, h / 2, rhs);
					auto fine = project(t + h, rk4(t + h / 2, mid, h / 2, rhs));
					auto drift = std::abs(length(fine) - initial);
					T err{};
					for (std::size_t i = 0; i < 3; ++i)
						for (std::size_t j = 0; j < Op::n; ++j)
							err = std::max(err, std::abs(fine[i][j] - full[i][j]) / 15);
					if (err > opt.tolerance)
					{
						h /= 2;
						continue;
					}
					state = fine;
					r.parameter = last ? end : t + h;
					r.point = *Op::Point::from_components(fine[0]);
					r.velocity = fine[1];
					r.transported = fine[2];
					r.error += err;
					r.length_drift = std::max(r.length_drift, drift);
					if (err < opt.tolerance / 32)
						h *= 2;
				}
				catch (const local::Failure& e)
				{
					r.status = classify(e.reason);
					if (r.status == PathStatus::non_finite || std::abs(h) <= opt.tolerance)
						break;
					r.status = PathStatus::complete;
					h /= 2;
				}
			}
			return r;
		}
	} // namespace paths
	template <class Op>
	auto geodesic(const Op& op, Path<Op> start, typename Op::T end, PathOptions<typename Op::T> opt = {})
	{
		return paths::integrate(op, start, end, opt, nullptr);
	}
	/// curve(t) supplies the raw parameters and their derivative in this patch.
	template <class Op, class Curve>
	auto parallel_transport(const Op& op, Path<Op> start, const Curve& curve, typename Op::T end,
	                        PathOptions<typename Op::T> opt = {})
	{
		return paths::integrate(op, start, end, opt, curve);
	}
	template <class A, class B>
	auto change_chart(const A& from, const B& to, const Path<A>& r) -> std::expected<Path<B>, NumericError>
	{
		auto f = coordinates::transition(from.chart(), to.chart(), r.point);
		if (!f)
			return std::unexpected(f.error());
		return Path<B>{f->point, f->push(r.velocity), f->push(r.transported), r.parameter,
		               r.error,  r.length_drift,      PathStatus::complete,   r.trials};
	}
} // namespace almond::math::calculus
