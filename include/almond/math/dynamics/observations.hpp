#pragma once

#include <algorithm>
#include <limits>
#include <vector>

#include "almond/math/dynamics/orbit.hpp"

namespace almond::math::dynamics
{
	struct Channels
	{
		bool history{}, extrema{}, initial = true, terminal = true;
		std::size_t window{};
		double tolerance{};
		bool stop_on_repeat{};
	};

	struct Repeat
	{
		StepIndex index, period;
		bool approximate;
	};

	/// Equality and difference operate on the full recurrence state, independently of the displayed channel.
	template <class State, class Project, class Trap, class Difference>
	struct Observations
	{
		using Value = std::remove_cvref_t<std::invoke_result_t<const Project&, const State&>>;
		Channels channels;
		[[no_unique_address]] Project project;
		[[no_unique_address]] Trap trap;
		[[no_unique_address]] Difference difference;
		std::vector<Value> history;
		std::vector<State> recent;
		std::optional<Repeat> repetition;
		double minimum = std::numeric_limits<double>::infinity(), maximum = -std::numeric_limits<double>::infinity();
		StepIndex samples{};
		bool valid_extrema = true;

		[[nodiscard]] auto valid() const -> bool
		{
			return channels.tolerance >= 0. && std::isfinite(channels.tolerance) &&
			       (!channels.stop_on_repeat || channels.window);
		}
		auto repeat(const State& x, StepIndex i) -> bool
		{
			const auto n = channels.window;
			if (!n || repetition)
				return false;
			for (std::size_t period = 1; period <= recent.size(); ++period)
			{
				const auto& previous = recent[(i - period) % n];
				const bool exact = x == previous;
				if (exact || (channels.tolerance > 0 && difference(x, previous) <= channels.tolerance))
				{
					repetition = Repeat{i, period, !exact};
					return channels.stop_on_repeat;
				}
			}
			if (recent.size() < n)
				recent.push_back(x);
			else
				recent[i % n] = x;
			return false;
		}

		void operator()(const State& state, StepIndex i, Stop stop)
		{
			if ((!i && !channels.initial) || (stop != Stop::budget && !channels.terminal))
				return;
			++samples;
			if (channels.history)
				history.push_back(project(state));
			if (channels.extrema)
			{
				auto d = static_cast<double>(trap(state));
				valid_extrema &= std::isfinite(d) && d >= 0;
				minimum = std::min(minimum, d);
				maximum = std::max(maximum, d);
			}
		}
	};

	template <class State, class Project, class Trap, class Difference>
	auto observe(Channels channels, Project project, Trap trap, Difference difference)
	{
		return Observations<State, Project, Trap, Difference>{
			channels, std::move(project), std::move(trap), std::move(difference), {}, {}, {}};
	}
} // namespace almond::math::dynamics
