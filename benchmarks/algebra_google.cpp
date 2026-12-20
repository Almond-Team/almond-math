#include <benchmark/benchmark.h>

#include "matrix_action.hpp"

namespace
{
	void matrix_action(benchmark::State& state)
	{
		const almond::math::benchmarks::MatrixAction input;
		const auto sample = input.evaluate();
		if (sample[0] != 50 || sample[1] != 122)
		{
			state.SkipWithError("Wrong matrix action");
			return;
		}
		for (auto iteration : state)
			benchmark::DoNotOptimize(input.evaluate());
		state.SetBytesProcessed(state.iterations() * static_cast<std::int64_t>(sizeof(input) + sizeof(sample)));
		state.counters["scalar_mul"] = 6;
		state.counters["scalar_add"] = 6;
	}
} // namespace
BENCHMARK(matrix_action)->Name("algebra/matrix_action");
