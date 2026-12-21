#pragma once
#include "almond/math/calculus/ode/step.hpp"
namespace almond::math::calculus::ode
{
	enum class Status
	{
		complete,
		event,
		invalid,
		non_finite,
		roundoff,
		budget,
		step_limit,
		event_failed
	};
	template <class T>
	struct Options
	{
		Method method = Method::dopri5;
		T initial = T(.1), atol = T(1e-7), rtol = T(1e-7), minimum{}, maximum = std::numeric_limits<T>::max();
		std::size_t evaluations = 100000, trials = 10000;
	};
	template <class T, class Y>
	struct Report
	{
		T time;
		Y value;
		Status status = Status::invalid;
		std::size_t accepted{}, rejected{}, evaluations{};
		std::optional<T> error;
	};
	struct Controller
	{
		template <class T>
		auto operator()(T ratio) const -> T
		{
			return ratio == 0 ? T(5) : std::clamp(T(.9) * std::pow(ratio, T(-.2)), T(.1), T(5));
		}
	};
	namespace implementation
	{
		struct Stop
		{
			Status reason;
		};
	} // namespace implementation
	template <std::floating_point T, class Y, class Field, class Ops = Linear, class Control = Controller,
	          class Observer = std::nullptr_t>
	auto integrate(T start, T end, Y initial, Field&& field, Options<T> o = {}, Ops ops = {}, Control control = {},
	               Observer observe = nullptr)
	{
		Report<T, Y> r{start, initial};
		const bool adaptive = o.method == Method::dopri5 || o.method == Method::rk4_halves;
		if (!std::isfinite(end - start) || !std::isfinite(o.initial) ||
		    !(o.initial > 0 && o.minimum >= 0 && o.maximum > 0 && o.maximum >= o.minimum) ||
		    !std::isfinite(o.atol + o.rtol) || o.atol < 0 || o.rtol < 0 || (adaptive && o.atol + o.rtol == 0) ||
		    !std::isfinite(ops.norm(initial)))
			return r;
		T size = std::clamp(o.initial, o.minimum, o.maximum);
		using implementation::Stop;
		auto f = [&](T t, const Y& y) -> Y
		{
			if (r.evaluations >= o.evaluations)
				throw Stop{Status::budget};
			if (!std::isfinite(t) || !std::isfinite(ops.norm(y)))
				throw Stop{Status::non_finite};
			++r.evaluations;
			Y k = field(t, y);
			if (!std::isfinite(ops.norm(k)))
				throw Stop{Status::non_finite};
			return k;
		};
		try
		{
			while (r.time != end)
			{
				if (r.accepted + r.rejected >= o.trials)
					throw Stop{Status::budget};
				const T left = end - r.time;
				const T h = std::copysign(std::min(std::abs(left), size), left);
				const T to = h == left ? end : r.time + h;
				if (to == r.time)
					throw Stop{Status::roundoff};
				auto trial = step(o.method, r.time, r.value, h, f, ops);
				auto magnitude = ops.norm(trial.value);
				if (!std::isfinite(magnitude))
					throw Stop{Status::non_finite};
				if (adaptive)
				{
					T scale = o.atol + o.rtol * std::max(ops.norm(r.value), magnitude);
					T err = ops.norm(trial.defect);
					if (!std::isfinite(err) || !std::isfinite(scale))
						throw Stop{Status::non_finite};
					r.error = err;
					T factor = control(err == 0 ? T{} : scale == 0 ? std::numeric_limits<T>::infinity() : err / scale);
					if (!std::isfinite(factor) || factor <= 0)
						throw Stop{Status::invalid};
					size = std::clamp(std::abs(h) * factor, o.minimum, o.maximum);
					if (err > scale)
					{
						++r.rejected;
						if (size >= std::abs(h))
							throw Stop{Status::step_limit};
						continue;
					}
				}
				if constexpr (!std::same_as<Observer, std::nullptr_t>)
				{
					if (observe(r, to, trial))
					{
						++r.accepted;
						r.status = Status::event;
						return r;
					}
				}
				r.time = to;
				r.value = trial.value;
				++r.accepted;
			}
			r.status = Status::complete;
		}
		catch (Stop stop)
		{
			r.status = stop.reason;
		}
		return r;
	}
} // namespace almond::math::calculus::ode
