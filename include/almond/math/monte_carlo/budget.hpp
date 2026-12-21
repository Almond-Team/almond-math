#pragma once
#include "almond/math/monte_carlo/variance.hpp"

namespace almond::math::monte_carlo
{
	enum class Stop
	{
		exhausted,
		target_reached
	};
	struct Budget
	{
		sampling::Word limit, pilot_per_stratum, check_every;
		double target_standard_error;
	};
	struct Run
	{
		Budget rule;
		Stop stop;
		std::uint64_t calls, pilot_calls;
		std::optional<Estimate> estimate;
	};
	struct Request
	{
		sampling::Word stratum;
		double parameter;
		bool pilot;
	};

	/// Independent pilot allocates draws between strata. Checkpoints, observation order and RNG addresses
	/// do not depend on scratch length. The stopping statistic is descriptive, not a confidence sequence.
	template <std::size_t N, class Batch>
	requires(N > 0 && N <= std::numeric_limits<sampling::Word>::max())
	[[nodiscard]] auto adaptive(sampling::Stream stream, std::array<double, N> masses, Budget budget,
	                            std::span<Request> requests, std::span<double> values, Batch&& evaluate)
		-> std::expected<Run, Error>
	{
		if (budget.pilot_per_stratum < 2 || !budget.check_every || !std::isfinite(budget.target_standard_error) ||
		    budget.target_standard_error < 0 || requests.empty() || values.size() != requests.size())
			return std::unexpected(Error::invalid_budget);
		double mass = 0;
		for (double w : masses)
		{
			if (!(w > 0 && std::isfinite(w)))
				return std::unexpected(Error::invalid_design);
			mass += w;
		}
		if (std::abs(mass - 1) > 4 * N * std::numeric_limits<double>::epsilon())
			return std::unexpected(Error::invalid_design);

		Run run{budget, Stop::exhausted, 0, 0, {}};
		const auto pilot = std::uint64_t(N) * budget.pilot_per_stratum;
		std::array<statistics::Moments<>, N> observations;
		std::array<double, N> scale{};
		std::array<unsigned, N> count{};
		// Fill exactly one checkpoint interval. Both caller buffers are reused.
		auto advance = [&](std::uint64_t end, bool training)
		{
			while (run.calls < end)
			{
				const auto size = static_cast<std::size_t>(std::min<std::uint64_t>(end - run.calls, requests.size()));
				for (std::size_t j = 0; j < size; ++j)
				{
					const auto address = run.calls + j;
					const auto sample = training ? address : address - run.pilot_calls;
					std::size_t k = static_cast<std::size_t>(sample % N);
					if (!training && sample >= 2 * N)
					{
						k = 0;
						for (std::size_t i = 1; i < N; ++i)
							if (scale[i] / (1. + count[i]) > scale[k] / (1. + count[k]))
								k = i;
					}
					const auto id = static_cast<sampling::Word>(k);
					requests[j] = {id, internal::unit(stream, static_cast<sampling::Word>(address), id), training};
					if (!training)
						++count[k];
				}
				std::ranges::fill(values.first(size), std::numeric_limits<double>::quiet_NaN());
				evaluate(std::span<const Request>{requests.first(size)}, values.first(size));
				for (std::size_t j = 0; j < size; ++j)
					if (!observations[requests[j].stratum].add(values[j]))
						return false;
				run.calls += size;
			}
			return true;
		};
		if (!advance(std::min<std::uint64_t>(budget.limit, pilot), true))
			return std::unexpected(Error::non_finite);
		run.pilot_calls = run.calls;
		if (run.calls == budget.limit)
			return run;
		bool constant = true;
		for (std::size_t i = 0; i < N; ++i)
		{
			auto var = observations[i].variance(0, statistics::Normalization::frequency);
			if (!var)
				return std::unexpected(Error::non_finite);
			scale[i] = masses[i] * std::sqrt(*var);
			constant = constant && scale[i] == 0;
		}
		if (constant)
			scale = masses;
		observations = {};
		while (run.calls < budget.limit)
		{
			const auto end = std::min<std::uint64_t>(budget.limit, run.calls + budget.check_every);
			if (!advance(end, false))
				return std::unexpected(Error::non_finite);
			if (run.calls - run.pilot_calls < N)
				continue;
			Estimate estimate{0, 0., ErrorModel::stratified, run.calls - run.pilot_calls, run.calls, run.pilot_calls};
			for (std::size_t i = 0; i < N; ++i)
			{
				estimate.value += masses[i] * observations[i].mean().value()[0];
				if (count[i] < 2)
					estimate.standard_error.reset();
				if (estimate.standard_error)
				{
					const auto se = observations[i].independent_standard_error(0, statistics::Normalization::frequency);
					if (!se)
						return std::unexpected(Error::non_finite);
					estimate.standard_error = std::hypot(*estimate.standard_error, masses[i] * (*se));
				}
			}
			if (!std::isfinite(estimate.value))
				return std::unexpected(Error::non_finite);
			run.estimate = estimate;
			if (estimate.standard_error && *estimate.standard_error <= budget.target_standard_error)
			{
				run.stop = Stop::target_reached;
				break;
			}
		}
		return run;
	}
} // namespace almond::math::monte_carlo
