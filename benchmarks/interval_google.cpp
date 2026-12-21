#include <benchmark/benchmark.h>

#include "../tests/cases/interval_reference.hpp"

namespace
{
	using namespace almond::math::tests::ranges;
	void enclosures(benchmark::State& state, Method method)
	{
		const auto inputs = samples();
		Outputs out{};
		if (!verify())
		{
			state.SkipWithError("Interval containment or FP restoration failed");
			return;
		}
		for (auto _ : state)
		{
			if (!evaluate(method, inputs, out))
			{
				state.SkipWithError("FP mode unsupported");
				return;
			}
			benchmark::ClobberMemory();
		}
		double width = 0, ambiguous = 0;
		for (const auto& [lo, hi] : out)
		{
			width += hi - lo;
			ambiguous += (lo <= 0 && hi >= 0 && lo != hi) ? 1 : 0;
		}
		state.counters["mean_width"] = width / count;
		state.counters["unknown"] = ambiguous / count;
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(count));
	}
	BENCHMARK_CAPTURE(enclosures, almond, Method::almond);
	BENCHMARK_CAPTURE(enclosures, boost_interval, Method::boost_interval);
} // namespace
