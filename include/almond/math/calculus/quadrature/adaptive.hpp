#pragma once
#include "almond/math/calculus/quadrature/pairs.hpp"
namespace almond::math::calculus::quadrature
{
	struct MaxNorm
	{
		template <class Y>
		auto operator()(const Y& value) const
		{
			if constexpr (detail::is_element<Y>)
			{
				typename Y::coefficient_type result{};
				for (auto x : std::span{value.coefficients().data(), Y::shape_type::size})
					result = std::max(result, std::abs(x));
				return result;
			}
			else
				return std::abs(value);
		}
	};

	namespace engine
	{
		template <typename T>
		auto valid(T a, T b, const Options<T>& o) -> bool
		{
			if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(b - a) || !std::isfinite(o.atol) ||
			    !std::isfinite(o.rtol) || o.atol < 0 || o.rtol < 0)
				return false;
			T start = std::min(a, b);
			for (auto x : o.breaks)
			{
				if (!(x > start && x < std::max(a, b)))
					return false;
				start = x;
			}
			return true;
		}
		template <class Y, class T, class Cell, class Evaluate, class Split, class Norm>
		void control(Report<Y, T>& r, const Options<T>& o, const std::vector<Cell>& cells, Evaluate evaluate,
		             Split split, Norm norm)
		{
			struct Part
			{
				Cell cell;
				Y value;
				T error;
			};
			std::vector<Part> parts;
			auto estimate = [&](Cell cell)
			{
				auto [low, high] = evaluate(cell);
				const T error = norm(high - low);
				if (!(error >= 0) || !std::isfinite(error) || !finite(high))
					throw Failure{Status::non_finite};
				return Part{cell, high, error};
			};
			for (const auto& cell : cells)
				parts.push_back(estimate(cell));
			for (;;)
			{
				Y sum{};
				T error{};
				auto worst = parts.begin();
				for (auto it = parts.begin(); it != parts.end(); ++it)
				{
					sum = sum + it->value;
					error += it->error;
					if (it->error > worst->error)
						worst = it;
				}
				const auto length = norm(sum);
				if (!finite(sum) || !(length >= 0) || !std::isfinite(length) || !std::isfinite(error))
					throw Failure{Status::non_finite};
				r.value = sum;
				r.error = error;
				if (error <= o.atol + o.rtol * length)
				{
					r.status = Status::estimated;
					return;
				}
				if (r.splits >= o.splits)
					throw Failure{Status::split_limit};
				auto [a, b] = split(worst->cell);
				auto left = estimate(a), right = estimate(b);
				*worst = std::move(left);
				parts.push_back(std::move(right));
				++r.splits;
			}
		}
	} // namespace engine

	template <std::floating_point T, class F, class Norm = MaxNorm>
	[[nodiscard]] auto integrate(T a, T b, F&& function, Options<T> options = {}, Norm norm = {})
	{
		using Y = std::remove_cvref_t<std::invoke_result_t<F&, T>>;
		Report<Y, T> r{options.rule};
		if (!engine::valid(a, b, options))
			return r;
		const bool reverse = b < a;
		if (reverse)
			std::swap(a, b);
		const bool sampled = options.rule <= Rule::gauss5;
		if (a == b)
		{
			if (!sampled)
				r.error = 0;
			r.status = sampled ? Status::fixed : Status::estimated;
			return r;
		}
		using Cell = std::pair<T, T>;
		std::vector<Cell> parts;
		for (auto end : options.breaks)
		{
			parts.emplace_back(a, end);
			a = end;
		}
		parts.emplace_back(a, b);
		try
		{
			if (sampled)
			{
				auto settings = options;
				settings.breaks = {};
				for (auto [lo, hi] : parts)
				{
					settings.budget = options.budget - r.evaluations;
					auto part = fixed(lo, hi, function, settings);
					r.evaluations += part.evaluations;
					if (!part)
						throw engine::Failure{part.status};
					r.value = r.value + part.value;
				}
				if (!engine::finite(r.value))
					throw engine::Failure{Status::non_finite};
				r.status = Status::fixed;
			}
			else
			{
				auto f = [&](T x)
				{
					return engine::sample(r, options, function, x);
				};
				auto evaluate = [&](Cell part)
				{
					return engine::pair(options.rule, part.first, part.second, f);
				};
				auto split = [](Cell part)
				{
					const auto mid = std::midpoint(part.first, part.second);
					if (mid == part.first || mid == part.second)
						throw engine::Failure{Status::roundoff};
					return std::pair{Cell{part.first, mid}, Cell{mid, part.second}};
				};
				engine::control(r, options, parts, evaluate, split, norm);
			}
		}
		catch (engine::Failure failure)
		{
			r.status = failure.status;
		}
		if (reverse)
			r.value = -r.value;
		return r;
	}
} // namespace almond::math::calculus::quadrature
