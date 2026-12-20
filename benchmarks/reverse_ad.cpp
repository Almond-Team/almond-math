#include <benchmark/benchmark.h>

#include "almond/math/calculus/reverse.hpp"

namespace
{
	using namespace almond::math::calculus::reverse;
	struct Shared
	{
		Tape<double> tape;
		Variable<double> x = tape.input(), y = tape.input(), s = x * y;
		std::array<Variable<double>, 2> outputs{s + s, s * s};
	};
	void measure_reverse(benchmark::State& state)
	{
		Shared shared;
		auto p = shared.tape.freeze(shared.outputs);
		std::array point{2., 3.};
		auto snapshot = p.linearize(point).value();
		state.counters["snapshot_bytes"] = static_cast<double>(snapshot.payload_bytes());
		auto check = snapshot.pullback(std::array{1., -1.}).value();
		if (check.components != std::vector<double>{-30, -20})
		{
			state.SkipWithError("Wrong pullback");
			return;
		}
		double w = -1;
		for (auto _ : state)
		{
			switch (state.range(0))
			{
				case 0:
					{
						Shared fresh;
						benchmark::DoNotOptimize(fresh.outputs);
						break;
					}
				case 1:
					{
						auto plan = shared.tape.freeze(shared.outputs);
						benchmark::DoNotOptimize(plan);
						break;
					}
				case 2:
					{
						state.PauseTiming();
						auto first = shared.tape.freeze(shared.outputs);
						state.ResumeTiming();
						auto r = first.linearize(point)->pullback(std::array{1., w}).value();
						benchmark::DoNotOptimize(r);
						state.PauseTiming();
						break;
					}
				case 3:
					{
						auto r = p.linearize(point)->pullback(std::array{1., w}).value();
						benchmark::DoNotOptimize(r);
						break;
					}
				case 4:
					{
						w = w == 0 ? -1 : 0;
						auto r = snapshot.pullback(std::array{1., w}).value();
						benchmark::DoNotOptimize(r);
						break;
					}
			}
			if (state.range(0) == 2)
				state.ResumeTiming();
		}
	}
	BENCHMARK(measure_reverse)->Name("ad/reverse")->DenseRange(0, 4)->UseRealTime();
} // namespace
