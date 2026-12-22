#pragma once

#include <numeric>

#include "almond/math/dynamics/batch.hpp"
#include "almond/math/fractals/distance.hpp"
#include "almond/math/geometry/primitives.hpp"

namespace almond::math::fractals
{
	enum class RayStop
	{
		active,
		contact,
		end,
		unresolved,
		budget_exhausted,
		invalid
	};
	enum class Intersection
	{
		unknown,
		approximate_hit,
		proven_miss
	};
	template <class T>
	struct MarchOptions
	{
		T begin{}, end = 10, tolerance = T{1e-4};
		unsigned steps = 128, refinements = 16;
	};
	template <class T>
	struct March
	{
		RayStop stop = RayStop::active;
		Intersection result = Intersection::unknown;
		T t{}, distance{};
		geometry::Point<T> point{};
		unsigned samples{}, refined{};
		bool certified = true;
		T next{}, lo{}, hi{}, left{};
		bool bracket = false;
		[[nodiscard]] static auto start(MarchOptions<T> opts) -> March
		{
			March m;
			if (!(opts.begin >= 0 && opts.end >= opts.begin && opts.tolerance > 0) || !std::isfinite(opts.end) ||
			    !std::isfinite(opts.tolerance))
				m.stop = RayStop::invalid;
			m.next = opts.begin;
			return m;
		}
		template <class Field>
		void advance(const geometry::Ray<T>& ray, const Field& f, MarchOptions<T> opts)
		{
			if (stop != RayStop::active)
				return;
			if ((!bracket && samples >= opts.steps) || (bracket && refined >= opts.refinements))
			{
				stop = RayStop::budget_exhausted;
				return;
			}
			auto p = ray.at(next);
			if (!p)
			{
				stop = RayStop::invalid;
				return;
			}
			const auto v = f(p->coordinates());
			const auto previous = t, prev_value = distance;
			t = next;
			point = *p;
			++samples;
			if (bracket)
				++refined;
			if (!v || !v->valid())
			{
				stop = RayStop::unresolved;
				return;
			}
			distance = v->value;
			certified &= v->kind != Guarantee::heuristic;
			const auto step = std::abs(distance);
			if (v->kind != Guarantee::lower_bound && step <= opts.tolerance)
			{
				stop = RayStop::contact;
				result = Intersection::approximate_hit;
				return;
			}
			if (bracket)
			{
				if (v->kind == Guarantee::lower_bound)
				{
					stop = RayStop::unresolved;
					return;
				}
				if (std::signbit(left) == std::signbit(distance))
					lo = t;
				else
					hi = t;
			}
			else if (samples > 1 && v->kind != Guarantee::lower_bound &&
			         std::signbit(distance) != std::signbit(prev_value))
			{
				bracket = true;
				lo = previous;
				left = prev_value;
				hi = t;
			}
			if (bracket)
			{
				next = std::midpoint(lo, hi);
				if (next == lo || next == hi)
					stop = RayStop::unresolved;
				return;
			}
			if (step > opts.end - t)
			{
				stop = RayStop::end;
				if (certified)
					result = Intersection::proven_miss;
				return;
			}
			next = std::min(t + step, opts.end);
			if (next <= t)
				stop = RayStop::unresolved;
		}
	};
	template <class T, class Field>
	[[nodiscard]] auto march(const geometry::Ray<T>& ray, const Field& field, MarchOptions<T> opts = {}) -> March<T>
	{
		auto result = March<T>::start(opts);
		while (result.stop == RayStop::active)
			result.advance(ray, field, opts);
		return result;
	}
	template <class T, class Field>
	[[nodiscard]] auto march_batch(StridedSpan<const dynamics::Sample<geometry::Ray<T>>> rays,
	                               StridedSpan<dynamics::Sample<March<T>>> results, std::span<size_t> active,
	                               const Field& field, MarchOptions<T> opts = {})
	{
		return dynamics::schedule(
			rays, results, active, dynamics::Schedule::compact,
			[&](const auto&)
			{
				return March<T>::start(opts);
			},
			[](const auto& r)
			{
				return r.stop == RayStop::active;
			},
			[&](const auto& ray, auto& out)
			{
				out.advance(ray.value, field, opts);
			});
	}
} // namespace almond::math::fractals
