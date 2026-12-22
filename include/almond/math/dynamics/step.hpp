#pragma once

#include <concepts>
#include <cstdint>
#include <functional>
#include <utility>

namespace almond::math::dynamics
{
	using StepIndex = std::uint64_t;

	/// Maps may return either the state or a checked state for a fallible orbit.
	template <class Initializer, class Transition>
	struct Recurrence
	{
		Initializer initialize;
		Transition step;
	};

	/// Bind an addressable stream. The stream can return a block of draws per source state.
	template <class Map, class Stream>
	[[nodiscard]] constexpr auto sampled(Map map, Stream stream)
	{
		return [map = std::move(map), stream = std::move(stream)](const auto& x, const auto& p, StepIndex i)
		{
			return std::invoke(map, x, p, i, std::invoke(stream, i));
		};
	}

	/// The index belongs to the source state. The first transition starts at zero.
	template <class Map, class State, class Parameters>
	concept StepMap = requires(const Map& f, const State& x, const Parameters& p, StepIndex i) {
		{
			std::invoke(f, x, p, i)
		} -> std::same_as<State>;
	};

	/// Fixed count for total maps. Use the checked orbit interface for fallible transitions.
	template <class State, class Parameters, StepMap<State, Parameters> Map>
	[[nodiscard]] constexpr auto iterate(State x, const Parameters& parameters, StepIndex count, const Map& map)
		-> State
	{
		for (StepIndex i = 0; i < count; ++i)
			x = std::invoke(map, std::as_const(x), parameters, i);
		return x;
	}
} // namespace almond::math::dynamics
