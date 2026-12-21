#include <benchmark/benchmark.h>
#include <chrono>
#include <string>

#include "../../examples/lighting_integral.hpp"

namespace
{
	using namespace almond::math::examples;
	void lighting(benchmark::State& state, LightingMethod method)
	{
		using Clock = std::chrono::steady_clock;
		const auto n = static_cast<unsigned>(state.range(0));
		const unsigned reps = method == LightingMethod::qmc ? 1 : 16;
		constexpr unsigned seed = 123456789;
		double squared = 0;
		for (unsigned r = 0; r < reps; ++r)
		{
			const auto first = Clock::now();
			const auto estimate = lighting_integral(method, {seed, method == LightingMethod::rqmc ? 8 * r : r}, n);
			const auto end = Clock::now();
			if (!estimate || !std::isfinite(*estimate))
			{
				state.SkipWithError(("invalid replicate " + std::to_string(r)).c_str());
				return;
			}
			if (r == 0)
				state.counters["first_ns"] = std::chrono::duration<double, std::nano>(end - first).count();
			const auto error = *estimate - 2 * std::numbers::pi;
			state.counters["estimate_" + std::to_string(r)] = *estimate;
			squared += error * error;
		}
		state.counters["seed"] = seed;
		state.counters["rmse"] = std::sqrt(squared / reps);
		state.counters["calls"] = n;
		state.counters["repeats"] = reps;
		state.counters["units"] = method == LightingMethod::qmc ? 0 : method == LightingMethod::rqmc ? 8 : n;
		// No preparation or dynamic workspace. The complete task is evaluated each iteration.
		state.counters["prepare_ns"] = 0;
		state.counters["workspace_bytes"] = 0;
		state.counters["workspace_allocations"] = 0;
		state.counters["radiance_model_flops"] = 6. * n;
		unsigned i = 0;
		for (auto _ : state)
		{
			unsigned r = i++ % reps;
			auto value = lighting_integral(method, {seed, method == LightingMethod::rqmc ? 8 * r : r}, n);
			benchmark::DoNotOptimize(value);
		}
	}
	const bool registered = []
	{
		for (auto [name, method] :
		     std::array{std::pair{"mc", LightingMethod::mc}, std::pair{"mis", LightingMethod::mis},
		                std::pair{"qmc", LightingMethod::qmc}, std::pair{"rqmc", LightingMethod::rqmc}})
			benchmark::RegisterBenchmark((std::string{"lighting/"} + name).c_str(), lighting, method)
				->RangeMultiplier(2)
				->Range(64, 4096)
				->UseRealTime();
		return true;
	}();
} // namespace
