#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include "almond/math/calculus/quadrature/gauss.hpp"
#include "almond/math/linalg/vector_ops.hpp"
namespace almond::math::calculus::quadrature
{
	enum class Rule
	{
		midpoint,
		trapezoid,
		simpson,
		gauss2,
		gauss3,
		gauss5,
		gauss35,
		kronrod15,
		clenshaw_curtis,
		tanh_sinh
	};
	enum class Status
	{
		fixed,
		estimated,
		budget,
		roundoff,
		invalid,
		non_finite,
		domain,
		split_limit
	};
	template <class T>
	struct Options
	{
		Rule rule = Rule::kronrod15;
		T atol = std::sqrt(std::numeric_limits<T>::epsilon()), rtol{};
		std::size_t budget = 100000, splits = 4096, panels = 2;
		std::span<const T> breaks{};
	};
	template <typename Y, typename T>
	struct Report
	{
		Rule rule;
		Y value{};
		std::optional<T> error;
		std::size_t evaluations{}, splits{};
		Status status = Status::invalid;
		[[nodiscard]] explicit operator bool() const
		{
			return status == Status::estimated || status == Status::fixed;
		}
	};
	namespace engine
	{
		struct Failure
		{
			Status status;
		};
		template <class Y>
		auto finite(const Y& value) -> bool
		{
			if constexpr (detail::is_element<Y>)
				return detail::finite(value);
			else
				return std::isfinite(value);
		}
		template <class Y, class T, class F>
		auto sample(Report<Y, T>& r, const Options<T>& options, F& f, T x) -> Y
		{
			if (r.evaluations >= options.budget)
				throw Failure{Status::budget};
			if (!std::isfinite(x))
				throw Failure{Status::roundoff};
			++r.evaluations;
			auto y = std::invoke(f, x);
			if (!finite(y))
				throw Failure{Status::non_finite};
			return y;
		}
		template <class T, class F, class Nodes>
		auto gauss(T a, T b, F& f, const Nodes& nodes)
		{
			using Y = std::remove_cvref_t<std::invoke_result_t<F&, T>>;
			Y total{};
			auto mid = std::midpoint(a, b);
			auto half = b - mid;
			T previous{};
			bool first = true;
			for (auto [node, weight] : nodes)
			{
				T x = mid + node * half;
				if (!(x > std::min(a, b) && x < std::max(a, b)) || (!first && previous == x))
					throw Failure{Status::roundoff};
				previous = x;
				first = false;
				total = total + f(x) * weight;
			}
			return total * half;
		}
		template <class T>
		auto uniform_weight(Rule rule, std::size_t i, std::size_t n) -> T
		{
			if (rule == Rule::midpoint)
				return 1;
			if (rule == Rule::trapezoid)
				return i == 0 || i == n ? T{.5} : T{1};
			return (i == 0 || i == n ? T{1} : i % 2 ? T{4} : T{2}) / 3;
		}
	} // namespace engine

	template <std::floating_point T, class F>
	[[nodiscard]] auto fixed(T a, T b, F&& function, Options<T> options)
	{
		using Y = std::remove_cvref_t<std::invoke_result_t<F&, T>>;
		Report<Y, T> r{options.rule};
		auto n = options.panels;
		if (!std::isfinite(a) || !std::isfinite(b) || !n || n == std::numeric_limits<std::size_t>::max() ||
		    options.rule > Rule::gauss5 || (options.rule == Rule::simpson && n % 2))
			return r;
		r.status = Status::fixed;
		if (a == b)
			return r;
		auto f = [&](T x)
		{
			return engine::sample(r, options, function, x);
		};
		try
		{
			if (options.rule >= Rule::gauss2)
			{
				switch (options.rule)
				{
					case Rule::gauss2:
						r.value = engine::gauss(a, b, f, rule2<T>);
						break;
					case Rule::gauss3:
						r.value = engine::gauss(a, b, f, rule3<T>);
						break;
					default:
						r.value = engine::gauss(a, b, f, rule5<T>);
						break;
				}
			}
			else
			{
				const T h = (b - a) / T(n);
				if (!std::isfinite(h) || h == 0)
					throw engine::Failure{Status::roundoff};
				const bool midpoint = options.rule == Rule::midpoint;
				T previous{};
				for (std::size_t i = 0; i < n + std::size_t(!midpoint); ++i)
				{
					const auto x = std::lerp(a, b, (T(i) + (midpoint ? T{.5} : T{})) / T(n));
					if ((i && x == previous) || (midpoint && (x == a || x == b)))
						throw engine::Failure{Status::roundoff};
					previous = x;
					r.value = r.value + f(x) * engine::uniform_weight<T>(options.rule, i, n);
				}
				r.value = r.value * h;
			}
			if (!engine::finite(r.value))
				throw engine::Failure{Status::non_finite};
		}
		catch (engine::Failure e)
		{
			r.status = e.status;
		}
		return r;
	}

	template <std::floating_point T>
	[[nodiscard]] auto table(std::span<const T> x, std::span<const T> y, Rule method) -> Report<T, T>
	{
		Report<T, T> r{method};
		if (x.size() != y.size() || x.size() < 2 || (method != Rule::simpson && method != Rule::trapezoid))
			return r;
		auto n = x.size() - 1;
		if (method == Rule::simpson && n % 2)
			return r;
		T h = (x.back() - x.front()) / T(n);
		if (!std::isfinite(h) || !h)
			return r;
		for (std::size_t i = 0; i <= n; ++i)
		{
			if (!std::isfinite(x[i]) || !std::isfinite(y[i]))
			{
				r.status = Status::non_finite;
				return r;
			}
			if (i)
			{
				const T step = x[i] - x[i - 1];
				if (!step || std::signbit(step) != std::signbit(h))
					return r;
				if (method == Rule::trapezoid)
					r.value += step * std::midpoint(y[i - 1], y[i]);
				else if (std::abs(step - h) >
				         16 * std::numeric_limits<T>::epsilon() * std::max(std::abs(h), std::abs(x[i])))
					return r;
			}
			if (method == Rule::simpson)
				r.value += y[i] * engine::uniform_weight<T>(method, i, n);
		}
		if (method == Rule::simpson)
			r.value *= h;
		r.status = std::isfinite(r.value) ? Status::fixed : Status::non_finite;
		return r;
	}
} // namespace almond::math::calculus::quadrature
