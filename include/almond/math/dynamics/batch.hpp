#pragma once

#include "almond/math/dynamics/orbit.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::dynamics
{
	enum class Schedule
	{
		masked,
		compact
	};

	template <class X>
	struct Sample
	{
		std::uint64_t id;
		X value;
	};

	[[nodiscard]] constexpr auto workspace(std::size_t n) noexcept
	{
		return storage::Workspace::for_elements<std::size_t>(n);
	}

	/// Only indices move. State, user-supplied sample IDs and observations remain in their original lanes.
	/// initialize(sample) creates the first result. advance(sample, result) advances one active lane.
	template <class X, class Y, class Initialize, class Active, class Advance>
	[[nodiscard]] auto schedule(StridedSpan<const Sample<X>> input, StridedSpan<Sample<Y>> output,
	                            std::span<std::size_t> indices, Schedule policy, const Initialize& initialize,
	                            const Active& active, const Advance& advance)
		-> std::expected<void, storage::BufferError>
	{
		const auto work = workspace(input.size());
		if (!work)
			return std::unexpected(work.error());
		auto checked = storage::validate_buffers(input, output, storage::Placement::separate, *work,
		                                         std::as_writable_bytes(indices));
		if (!checked)
			return checked;

		std::size_t count = 0;
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			output[i] = {input[i].id, initialize(input[i])};
			if (active(output[i].value))
				indices[count++] = i;
		}
		while (count)
		{
			std::size_t remaining = 0;
			const bool compact = policy == Schedule::compact;
			const auto width = compact ? count : input.size();
			for (std::size_t j = 0; j < width; ++j)
			{
				const auto i = compact ? indices[j] : j;
				auto& lane = output[i].value;
				if (!compact && !active(lane))
					continue;
				advance(input[i], lane);
				if (active(lane))
					indices[remaining++] = i;
			}
			count = remaining;
		}
		return {};
	}

	template <class X, class S, class Map, class P, class Inspect>
	[[nodiscard]] auto trace_batch(StridedSpan<const Sample<X>> input, StridedSpan<Sample<Orbit<S>>> output,
	                               std::span<std::size_t> indices, Schedule policy, const Map& map, const P& p,
	                               StepIndex limit, const Inspect& inspect)
	{
		return schedule(
			input, output, indices, policy,
			[&](const Sample<X>& sample)
			{
				return trace(map, sample.value, p, 0, inspect);
			},
			[limit](const Orbit<S>& lane)
			{
				return lane.stop == Stop::budget && lane.index < limit;
			},
			[&](const Sample<X>&, Orbit<S>& lane)
			{
				detail::advance(lane, p, lane.index + 1, map.step, inspect);
			});
	}
} // namespace almond::math::dynamics
