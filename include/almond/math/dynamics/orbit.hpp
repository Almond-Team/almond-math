#pragma once

#include <cmath>
#include <expected>
#include <optional>
#include <type_traits>

#include "almond/math/dynamics/step.hpp"

namespace almond::math::dynamics
{
	enum class Stop
	{
		budget,
		converged,
		escaped,
		periodic,
		singular,
		precision_loss,
		nonfinite,
		invalid_parameters
	};
	enum class Fault
	{
		singular,
		precision_loss,
		nonfinite,
		invalid_parameters
	};

	template <class State>
	using Checked = std::expected<State, Fault>;

	struct Criteria
	{
		bool converged{}, escaped{}, periodic{};
		std::optional<Fault> failure{};
	};

	struct Unobserved
	{
		constexpr void operator()(const auto&, StepIndex, Stop) const noexcept {}
	};

	template <class State, class Observer = Unobserved>
	struct Orbit
	{
		std::optional<State> last;
		StepIndex index{}, transitions{};
		Stop stop = Stop::budget;
		[[no_unique_address]] Observer observations;
	};

	namespace detail
	{
		constexpr auto cause(Fault error) -> Stop
		{
			switch (error)
			{
				case Fault::singular:
					return Stop::singular;
				case Fault::precision_loss:
					return Stop::precision_loss;
				case Fault::nonfinite:
					return Stop::nonfinite;
				default:
					return Stop::invalid_parameters;
			}
		}
		template <class T>
		constexpr auto candidate(T value) -> Checked<T>
		{
			return value;
		}
		template <class T>
		constexpr auto candidate(Checked<T> value) -> Checked<T>
		{
			return value;
		}

		template <class S, class O, class Inspect>
		constexpr void accept(Orbit<S, O>& result, Checked<S> value, const Inspect& inspect)
		{
			if (!value)
			{
				result.stop = cause(value.error());
				return;
			}
			if constexpr (std::floating_point<S>)
			{
				if (!std::isfinite(*value))
				{
					result.stop = Stop::nonfinite;
					return;
				}
			}
			const Criteria c = std::invoke(inspect, std::as_const(*value), result.index);
			if (c.failure)
			{
				result.stop = cause(*c.failure);
				return;
			}
			result.last.emplace(std::move(*value));
			result.transitions = result.index;
			bool periodic = c.periodic;
			if constexpr (requires { result.observations.repeat(*result.last, result.index); })
				if (!c.converged && !c.escaped)
					periodic |= result.observations.repeat(std::as_const(*result.last), result.index);
			result.stop = c.converged ? Stop::converged :
			              c.escaped   ? Stop::escaped :
			              periodic    ? Stop::periodic :
			                            Stop::budget;
			std::invoke(result.observations, std::as_const(*result.last), result.index, result.stop);
		}
		template <class S, class O, class P, class Step, class Inspect>
		constexpr void advance(Orbit<S, O>& result, const P& p, StepIndex limit, const Step& step,
		                       const Inspect& inspect)
		{
			while (result.stop == Stop::budget && result.index < limit)
			{
				auto next = candidate(std::invoke(step, std::as_const(*result.last), p, result.index));
				++result.index;
				accept(result, std::move(next), inspect);
			}
		}
	} // namespace detail

	/// A checked initializer validates configuration before producing x0.
	/// For structured states inspect must check component validity before testing goals.
	template <class Map, class Input, class P, class Inspect, class Observer = Unobserved>
	[[nodiscard]] constexpr auto trace(const Map& map, const Input& input, const P& p, StepIndex limit,
	                                   const Inspect& inspect, Observer observer = {})
	{
		using S = typename decltype(detail::candidate(std::invoke(map.initialize, input, p, StepIndex{})))::value_type;
		Orbit<S, Observer> result{std::nullopt, 0, 0, Stop::budget, std::move(observer)};
		if constexpr (requires { result.observations.valid(); })
			if (!result.observations.valid())
			{
				result.stop = Stop::invalid_parameters;
				return result;
			}
		auto initial = detail::candidate(std::invoke(map.initialize, input, p, StepIndex{}));
		detail::accept(result, std::move(initial), inspect);
		detail::advance(result, p, limit, map.step, inspect);
		return result;
	}
} // namespace almond::math::dynamics
