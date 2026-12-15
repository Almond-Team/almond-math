#include <benchmark/benchmark.h>

#include "almond/math/core/arithmetic.hpp"

namespace
{
	void add_coefficients(benchmark::State& state)
	{
		auto lhs = static_cast<double>(state.range(0));
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(lhs);
			benchmark::DoNotOptimize(almond::math::add(lhs, 5.0));
		}
	}
} // namespace

BENCHMARK(add_coefficients)->Arg(2);
