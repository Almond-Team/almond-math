#include <benchmark/benchmark.h>

#include "comparison.hpp"

namespace
{
	using namespace paired_orbit;
	void paired(benchmark::State& state)
	{
		const auto mode = static_cast<Mode>(state.range(0));
		Fixture f(mode);
		f.check();
		const auto before = f.run.statistics();
		const auto calls = f.run.evaluations(f.h.ports.state.node);
		for (auto _ : state)
		{
			auto result = f.evaluate();
			benchmark::DoNotOptimize(result);
		}
		const auto after = f.run.statistics();
		const auto n = double(state.iterations());
		auto repeats = (f.run.evaluations(f.h.ports.state.node) - calls) / n;
		state.SetLabel(names[state.range(0)]);
		state.counters["hits"] = (after.hits - before.hits) / n;
		state.counters["evictions"] = (after.evictions - before.evictions) / n;
		state.counters["bypasses"] = (after.bypasses - before.bypasses) / n;
		state.counters["evaluations"] = (after.evaluations - before.evaluations) / n + f.fresh_stats.evaluations;
		state.counters["transitions"] = mode == Mode::resume ?
		                                    65. * 192 :
		                                    65. * 256 * ((mode == Mode::direct || mode == Mode::cold) ? 1. : repeats);
		state.counters["copied_lanes"] = mode == Mode::copy || mode == Mode::resume ? 65. : 0.;
		state.counters["peak_cached_bytes"] = double(after.peak_bytes + f.fresh_stats.peak_bytes);
		state.counters["cached_bytes"] = double(after.bytes);
		state.counters["external_prefix_bytes"] = double(f.prefix.lanes.capacity() * sizeof(f.prefix.lanes[0]));
		f.check();
	}
	BENCHMARK(paired)->DenseRange(0, static_cast<int>(names.size()) - 1)->UseRealTime();
} // namespace
