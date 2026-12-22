#include <benchmark/benchmark.h>

#include "operations.hpp"

namespace
{
	using namespace gs_bench::operations;
	void operation(benchmark::State& state, Path path)
	{
		const Fixture fixture;
		const auto check = validate(fixture, path);
		if (!check.valid)
		{
			state.SkipWithError("GS result or checksum outside FP64 tolerance");
			return;
		}
		std::size_t index{};
		for (auto _ : state)
		{
			auto out = fixture.run(path, index);
			benchmark::DoNotOptimize(out);
			index = (index + 1) % rows;
		}
		state.SetItemsProcessed(state.iterations());
		state.counters["max_abs"] = check.max_absolute;
		state.counters["checksum"] = check.checksum;
	}

	[[maybe_unused]] const bool registered = []
	{
		for (auto scenario : scenarios)
			benchmark::RegisterBenchmark(scenario.name, operation, scenario.path);
		return true;
	}();
} // namespace
