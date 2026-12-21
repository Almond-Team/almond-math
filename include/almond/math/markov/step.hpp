#pragma once
#include <cmath>
#include <limits>

#include "almond/math/sampling/philox.hpp"
namespace almond::math::markov
{
	enum class Decision
	{
		accepted,
		rejected,
		outside,
		irreversible
	};
	struct Acceptance
	{
		std::size_t accepted{}, attempted{};
		auto rate() const noexcept -> std::expected<double, NumericError>
		{
			if (!attempted)
				return std::unexpected(NumericError::zero_length);
			return double(accepted) / double(attempted);
		}
	};
	struct Step
	{
		Decision decision;
		double log_probability;
	};
	template <class T>
	struct State
	{
		T value;
		double log_target;
		Acceptance statistics;
	};
	template <class T>
	struct Proposal
	{
		T value;
		double log_target, log_forward, log_reverse;
	};
	template <class T>
	auto metropolis(State<T>& state, const Proposal<T>& p, double u) -> std::expected<Step, NumericError>
	{
		constexpr double impossible = -std::numeric_limits<double>::infinity();
		if (!(u > 0 && u < 1) || !std::isfinite(state.log_target) || !std::isfinite(p.log_forward) ||
		    !(std::isfinite(p.log_target) || p.log_target == impossible) ||
		    !(std::isfinite(p.log_reverse) || p.log_reverse == impossible))
			return std::unexpected(NumericError::invalid_argument);
		if (state.statistics.attempted == SIZE_MAX || state.statistics.accepted > state.statistics.attempted)
			return std::unexpected(NumericError::out_of_range);
		if (p.log_target == impossible || p.log_reverse == impossible)
		{
			++state.statistics.attempted;
			return Step{p.log_target == impossible ? Decision::outside : Decision::irreversible, impossible};
		}
		auto log_ratio = p.log_target - state.log_target + (p.log_reverse - p.log_forward);
		if (std::isnan(log_ratio))
			return std::unexpected(NumericError::out_of_range);
		++state.statistics.attempted;
		double log_alpha = std::min(0., log_ratio);
		if (std::log(u) >= log_alpha)
			return Step{Decision::rejected, log_alpha};
		state.value = p.value;
		state.log_target = p.log_target;
		++state.statistics.accepted;
		return Step{Decision::accepted, log_alpha};
	}
	/// Cutoffs count tenths. A multiple of ten near 3*2^30 exercises rejection sampling.
	struct Binary
	{
		sampling::Word chain{}, step{}, value{};
		auto advance(sampling::Stream stream, unsigned up, unsigned down, unsigned budget = 64)
			-> std::expected<unsigned, sampling::DrawError>
		{
			if (value > 1 || up > 10 || down > 10)
				return std::unexpected(sampling::DrawError::invalid_bound);
			if (step == UINT32_MAX)
				return std::unexpected(sampling::DrawError::range_overflow);
			auto draw = sampling::uniform_below(stream, {chain, step, 0, 0}, 3221225470u, budget);
			if (!draw)
				return std::unexpected(draw.error());
			value ^= unsigned(draw->value % 10 < (value ? down : up));
			++step;
			return draw->attempts;
		}
	};
} // namespace almond::math::markov
