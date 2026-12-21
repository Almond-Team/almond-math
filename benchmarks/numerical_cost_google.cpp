#include <benchmark/benchmark.h>

#include "../tests/cases/numerical_cost.hpp"

namespace
{
	void numerical_cost_control(benchmark::State& state)
	{
		using namespace almond::math::tests::numerical;
		auto input = samples;
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(input);
			auto result = squared_norm(input);
			benchmark::DoNotOptimize(result);
		}
		const auto c = observe();
		if (!valid(c))
		{
			state.SkipWithError("Operation or workspace count mismatch");
			return;
		}
		state.counters["calls"] = static_cast<double>(c.calls);
		state.counters["add"] = static_cast<double>(c.additions);
		state.counters["mul"] = static_cast<double>(c.multiplications);
		state.counters["setup_allocations"] = static_cast<double>(c.allocations);
		state.counters["setup_bytes"] = static_cast<double>(c.bytes);
		state.counters["peak_bytes"] = static_cast<double>(c.peak);
	}
} // namespace
BENCHMARK(numerical_cost_control);
