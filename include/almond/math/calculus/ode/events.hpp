#pragma once
#include "almond/math/calculus/ode/integrate.hpp"
#include "almond/math/roots/bracket.hpp"
namespace almond::math::calculus::ode
{
	enum class Direction
	{
		either,
		rising,
		falling
	};
	template <class T, class Y>
	struct DenseStep
	{
		T start, end;
		Y from, to, first, last;
		auto at(T t) const -> std::optional<Y>
		{
			if (!(t >= std::min(start, end) && t <= std::max(start, end)) || start == end)
				return {};
			if (t == start)
				return from;
			if (t == end)
				return to;
			T h = end - start, u = (t - start) / h;
			auto delta = Linear::add(to, from, T(-1));
			auto y = Linear::add(from, delta, u * u * (3 - 2 * u));
			y = Linear::add(y, first, h * u * (1 - u) * (1 - u));
			return Linear::add(y, last, h * u * u * (u - 1));
		}
	};
	// Crossing sense follows traversal. The first interval is closed, subsequent starts are excluded.
	template <class T, class Y, class Field, class Event, class Hit, class Output>
	auto events(T start, T end, Y initial, Field&& f, Options<T> o, Event event, Direction direction, bool terminal,
	            Hit hit, Output output)
	{
		using implementation::Stop;
		if (o.method != Method::dopri5)
			return Report<T, Y>{start, initial};
		auto observe = [&](Report<T, Y>& r, T to, const Trial<Y>& trial)
		{
			DenseStep<T, Y> curve{r.time, to, r.value, trial.value, trial.first, trial.last};
			T a = event(r.time, r.value), b = event(to, trial.value);
			if (!std::isfinite(a) || !std::isfinite(b))
				throw Stop{Status::event_failed};
			bool crossing = (a == 0 && r.accepted == 0) || (a != 0 && (b == 0 || std::signbit(a) != std::signbit(b)));
			if (crossing && (direction == Direction::either || (direction == Direction::rising ? b > a : b < a)))
			{
				auto root = roots::brent(
					[&](T t)
					{
						return event(t, *curve.at(t));
					},
					std::min(r.time, to), std::max(r.time, to));
				if (!root.converged())
					throw Stop{Status::event_failed};
				T t = *root.estimate;
				Y y = *curve.at(t);
				hit(t, y);
				if (terminal)
				{
					output(curve, t);
					r.time = t;
					r.value = y;
					return true;
				}
			}
			output(curve, to);
			return false;
		};
		return integrate(start, end, initial, f, o, Linear{}, Controller{}, observe);
	}
} // namespace almond::math::calculus::ode
