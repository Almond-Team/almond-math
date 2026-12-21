#pragma once
#include <array>
#include <optional>

#include "almond/math/calculus/quadrature/adaptive.hpp"
namespace almond::math::calculus::ode
{
	enum class Method
	{
		euler,
		midpoint,
		rk4,
		rk4_halves,
		dopri5
	};
	struct Linear
	{
		template <class Y, class T>
		static auto add(Y y, const Y& k, T h) -> Y
		{
			if constexpr (requires { y + k * h; })
				return y + k * h;
			else
			{
				for (std::size_t i = 0; i < y.size(); ++i)
					y[i] = add(y[i], k[i], h);
				return y;
			}
		}
		template <class Y>
		static auto norm(const Y& y)
		{
			if constexpr (requires { y.size(); } && !detail::is_element<Y>)
			{
				decltype(norm(y[0])) n{};
				for (const auto& part : y)
				{
					auto v = norm(part);
					if (!std::isfinite(v))
						return v;
					n = std::max(v, n);
				}
				return n;
			}
			else
				return quadrature::engine::finite(y) ?
				           quadrature::MaxNorm{}(y) :
				           std::numeric_limits<decltype(quadrature::MaxNorm{}(y))>::infinity();
		}
	};
	template <class Y>
	struct Trial
	{
		Y value, defect{}, first{}, last{};
	};
	template <class T, class Y, class Field, class Ops = Linear>
	auto rk4(T t, const Y& y, T h, Field& f, Ops ops = {})
	{
		auto a = f(t, y);
		auto b = f(t + h / 2, ops.add(y, a, h / 2));
		auto c = f(t + h / 2, ops.add(y, b, h / 2));
		auto d = f(t + h, ops.add(y, c, h));
		return ops.add(y, ops.add(ops.add(a, ops.add(b, c, T(1)), T(2)), d, T(1)), h / 6);
	}
	template <class T, class Y, class Field, class Ops = Linear>
	auto step(Method method, T t, const Y& y, T h, Field& f, Ops ops = {}) -> Trial<Y>
	{
		if (method == Method::rk4)
			return {rk4(t, y, h, f, ops)};
		if (method == Method::rk4_halves)
		{
			auto full = rk4(t, y, h, f, ops);
			auto mid = rk4(t, y, h / 2, f, ops);
			auto fine = rk4(t + h / 2, mid, h / 2, f, ops);
			return {fine, ops.add(Y{}, ops.add(fine, full, T(-1)), T(1) / 15)};
		}
		auto a = f(t, y);
		if (method == Method::euler)
			return {ops.add(y, a, h)};
		if (method == Method::midpoint)
			return {ops.add(y, f(t + h / 2, ops.add(y, a, h / 2)), h)};
		// Dormand-Prince tableau. Each row accumulates increments before adding the state.
		auto sum = [&](std::initializer_list<std::pair<const Y*, T>> terms)
		{
			Y k{};
			for (auto [v, w] : terms)
				k = ops.add(k, *v, w);
			return k;
		};
		auto b = f(t + h / 5, ops.add(y, a, h / 5));
		auto c = f(t + 3 * h / 10, ops.add(y, sum({{&a, T(3) / 40}, {&b, T(9) / 40}}), h));
		auto d = f(t + 4 * h / 5, ops.add(y, sum({{&a, T(44) / 45}, {&b, -T(56) / 15}, {&c, T(32) / 9}}), h));
		auto e = f(
			t + 8 * h / 9,
			ops.add(y, sum({{&a, T(19372) / 6561}, {&b, -T(25360) / 2187}, {&c, T(64448) / 6561}, {&d, -T(212) / 729}}),
			        h));
		auto g = f(t + h, ops.add(y,
		                          sum({{&a, T(9017) / 3168},
		                               {&b, -T(355) / 33},
		                               {&c, T(46732) / 5247},
		                               {&d, T(49) / 176},
		                               {&e, -T(5103) / 18656}}),
		                          h));
		auto next = ops.add(
			y,
			sum({{&a, T(35) / 384}, {&c, T(500) / 1113}, {&d, T(125) / 192}, {&e, -T(2187) / 6784}, {&g, T(11) / 84}}),
			h);
		auto last = f(t + h, next);
		auto delta = sum({{&a, T(71) / 57600},
		                  {&c, -T(71) / 16695},
		                  {&d, T(71) / 1920},
		                  {&e, -T(17253) / 339200},
		                  {&g, T(22) / 525},
		                  {&last, -T(1) / 40}});
		return {next, ops.add(Y{}, delta, h), a, last};
	}
} // namespace almond::math::calculus::ode
