#pragma once

#include <array>

#include "almond/math/dynamics/graph.hpp"

namespace almond::math::dynamics
{
	struct Interval
	{
		std::uint64_t series, revision;
		StepIndex begin, end;
		friend bool operator==(const Interval&, const Interval&) = default;
	};

	template <class S, class Delta>
	struct Publication
	{
		Interval range;
		Block<S> state;
		Delta contribution;
	};

	/// Copy the two owned results only after both requests succeeded in the same execution.
	template <class S, class O, class Delta>
	requires(!graph::borrowed_value<Delta> && !graph::borrowed_value<S>)
	[[nodiscard]] auto publish(graph::Execution& run, BlockPorts<S, O, Delta> ports, Interval range)
		-> std::expected<Publication<S, Delta>, graph::Failure>
	{
		const auto completed = run.run(std::array{ports.state.node, ports.contribution.node});
		if (!completed)
			return std::unexpected(completed.error());
		auto state = run.read_ref(ports.state);
		if (!state)
			return std::unexpected(state.error());
		const auto& block = state->get();
		if (!block.initialized || range.begin > range.end || range.end != block.limit || range.begin != block.begin)
			return std::unexpected(graph::Failure{graph::Error::domain, ports.state.node});
		auto contribution = run.read(ports.contribution);
		if (!contribution)
			return std::unexpected(contribution.error());
		return Publication<S, Delta>{range, block, std::move(*contribution)};
	}

	/// Single-writer handoff. A producer can retry without overwriting an accepted range.
	template <class S, class Delta>
	requires std::is_nothrow_move_constructible_v<Publication<S, Delta>>
	[[nodiscard]] auto deliver(std::optional<Publication<S, Delta>>& current, Interval expected,
	                           Publication<S, Delta> incoming) -> bool
	{
		if (incoming.range != expected || incoming.state.begin != expected.begin ||
		    incoming.state.limit != expected.end || !incoming.state.initialized)
			return false;
		if (current)
		{
			const auto& last = current->range;
			if (last.series == expected.series && last.revision == expected.revision)
			{
				if (expected.begin != last.end || expected.end <= last.end ||
				    current->state.identity != incoming.state.identity)
					return false;
			}
			else if (expected.begin != 0)
				return false;
		}
		else if (expected.begin != 0)
			return false;
		current.emplace(std::move(incoming));
		return true;
	}
} // namespace almond::math::dynamics
