#pragma once

#include <benchmark/benchmark.h>
#include <chrono>
#include <string>

#include "control.hpp"

namespace spectral_controls
{
	enum class Phase
	{
		prepare,
		first,
		repeat,
		total
	};

	template <class Case, Phase stage>
	void measure(benchmark::State& state)
	{
		const auto observed = observe<Case>();
		if (!observed.verified)
		{
			state.SkipWithError("invalid result or resource counts");
			return;
		}
		auto& resource = *std::pmr::get_default_resource();
		auto warm = Case::prepare(resource);
		auto initial = Case::run(warm);
		benchmark::DoNotOptimize(initial);
		using Clock = std::chrono::steady_clock;
		for (auto _ : state)
		{
			auto timed = [&](auto operation)
			{
				const auto begin = Clock::now();
				auto result = operation();
				benchmark::DoNotOptimize(result);
				const auto end = Clock::now();
				state.SetIterationTime(std::chrono::duration<double>(end - begin).count());
			};
			if constexpr (stage == Phase::prepare)
				timed(
					[&]
					{
						return Case::prepare(resource);
					});
			else if constexpr (stage == Phase::first)
			{
				auto fresh = Case::prepare(resource);
				timed(
					[&]
					{
						return Case::run(fresh);
					});
			}
			else if constexpr (stage == Phase::repeat)
				timed(
					[&]
					{
						return Case::run(warm);
					});
			else
			{
				const auto begin = Clock::now();
				{
					auto plan = Case::prepare(resource);
					auto result = Case::run(plan);
					benchmark::DoNotOptimize(result);
				}
				state.SetIterationTime(std::chrono::duration<double>(Clock::now() - begin).count());
			}
		}
		const auto& count = stage == Phase::first ? observed.first : observed.repeat;
		constexpr bool setup = stage == Phase::prepare || stage == Phase::total;
		state.counters["allocations"] = static_cast<double>(setup ? observed.setup.allocations : count.allocations);
		state.counters["bytes"] = static_cast<double>(setup ? observed.setup.bytes : count.bytes);
		state.counters["peak_live_bytes"] = static_cast<double>(observed.setup.peak);
		state.counters["kernel_items"] = stage == Phase::prepare ? 0. : static_cast<double>(count.calls);
		state.counters["kernel_model_flops"] = stage == Phase::prepare ? 0. : static_cast<double>(Case::model_flops);
	}
	template <class Case>
	auto stages(std::string name) -> bool
	{
		benchmark::RegisterBenchmark((name + "/prepare").c_str(), measure<Case, Phase::prepare>)->UseManualTime();
		benchmark::RegisterBenchmark((name + "/first").c_str(), measure<Case, Phase::first>)->UseManualTime();
		benchmark::RegisterBenchmark((name + "/repeat").c_str(), measure<Case, Phase::repeat>)->UseManualTime();
		benchmark::RegisterBenchmark((name + "/total").c_str(), measure<Case, Phase::total>)->UseManualTime();
		return true;
	}
} // namespace spectral_controls
