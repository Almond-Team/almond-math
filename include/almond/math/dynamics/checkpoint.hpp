#pragma once

#include "almond/math/dynamics/orbit.hpp"

namespace almond::math::dynamics
{
	/// Revisions are supplied by the owner. Include the step, parameters, precision and stopping rule in model.
	struct Identity
	{
		std::uint64_t model{}, input{}, stream{}, observations{};
		friend bool operator==(const Identity&, const Identity&) = default;
	};

	enum class ResumeError
	{
		changed_input,
		missing_channel,
		earlier_limit,
		invalid_snapshot
	};

	template <class S, class O>
	struct Checkpoint
	{
		Identity identity;
		std::uint64_t channels;
		Orbit<S, O> orbit;
	};

	template <class S, class O>
	[[nodiscard]] auto save(Identity id, std::uint64_t channels, Orbit<S, O> orbit) -> Checkpoint<S, O>
	{
		return {id, channels, std::move(orbit)};
	}

	/// The caller retains the old prefix, including all owned observation buffers.
	template <class S, class O, class P, class Map, class Inspect>
	[[nodiscard]] auto resume(const Checkpoint<S, O>& prefix, Identity id, std::uint64_t required, StepIndex limit,
	                          const Map& map, const P& p, const Inspect& inspect)
		-> std::expected<Checkpoint<S, O>, ResumeError>
	{
		if (prefix.identity != id)
			return std::unexpected(ResumeError::changed_input);
		if (required & ~prefix.channels)
			return std::unexpected(ResumeError::missing_channel);
		if (limit < prefix.orbit.index)
			return std::unexpected(ResumeError::earlier_limit);
		if (prefix.orbit.stop == Stop::budget && (!prefix.orbit.last || prefix.orbit.index != prefix.orbit.transitions))
			return std::unexpected(ResumeError::invalid_snapshot);
		auto next = prefix;
		detail::advance(next.orbit, p, limit, map.step, inspect);
		return next;
	}
} // namespace almond::math::dynamics
