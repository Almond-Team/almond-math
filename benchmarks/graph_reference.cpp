#include <array>
#include <benchmark/benchmark.h>
#include <numeric>
#include <vector>

#include "almond/math/graph.hpp"

namespace
{
	using Array = std::vector<double>;

	void consume(const Array& values)
	{
		auto data = values.data();
		benchmark::DoNotOptimize(data);
		benchmark::ClobberMemory();
	}

	template <bool Borrow>
	void read_array(benchmark::State& state)
	{
		namespace graph = almond::math::graph;
		Array expected(4096);
		std::iota(expected.begin(), expected.end(), 1.);
		graph::Recorder recorder;
		auto source = recorder.input<Array>("source");
		auto out = recorder.output("array", source);
		graph::Execution run{recorder.finish().value()};
		run.set(source, expected).value();
		run.run(std::array{out.node}).value();
		const auto& published = run.read_ref(out).value().get();
		const auto* address = published.data();
		const auto snapshot = run.read(out).value();
		if (published != expected || snapshot != expected || address == snapshot.data())
		{
			state.SkipWithError("Wrong published array or aliased copy");
			return;
		}

		// Measure access to the already published output. Allocation counts come from graph_memory.
		const auto before = run.statistics();
		for (auto _ : state)
		{
			if constexpr (Borrow)
				consume(run.read_ref(out).value().get());
			else
				consume(run.read(out).value());
		}
		const auto& again = run.read_ref(out).value().get();
		if (again.data() != address || again != expected || run.statistics().evaluations != before.evaluations)
			state.SkipWithError("Reading changed the published result");
		state.counters["param_elements"] = static_cast<double>(expected.size());
		state.counters["budget_bytes"] = 0.;
		state.counters["executed"] = 0.;
	}

	BENCHMARK(read_array<false>)->Name("graph_read/copy")->UseRealTime();
	BENCHMARK(read_array<true>)->Name("graph_read/ref")->UseRealTime();
} // namespace
