#include <benchmark/benchmark.h>

#include "../tests/cases/tesseract.hpp"
namespace
{
	using Cube = almond::math::tests::Tesseract<double>;
	void prepare(benchmark::State& state)
	{
		double w = 0;
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(w);
			auto frame = Cube::slice(w);
			benchmark::DoNotOptimize(frame);
		}
	}
	void reuse(benchmark::State& state)
	{
		Cube cube;
		const auto frame = Cube::slice(0);
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(cube.vertices);
			auto projected = project_vertices(*frame, cube.vertices);
			benchmark::DoNotOptimize(projected);
		}
		state.SetItemsProcessed(16 * state.iterations());
	}
} // namespace
BENCHMARK(prepare)->Name("algebra/projection/prepare");
BENCHMARK(reuse)->Name("algebra/projection/reuse16");
