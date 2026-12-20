#include <benchmark/benchmark.h>

#include "../tests/cases/loss_provider.hpp"
#include "../tests/cases/providers.hpp"

namespace
{
	using namespace almond::math::tests::providers;
	template <auto Method>
	void measure(benchmark::State& state)
	{
		double x = 3;
		if (Method(x) != 6)
		{
			state.SkipWithError("Wrong derivative of square");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(x);
			auto result = Method(x);
			benchmark::DoNotOptimize(result);
		}
	}
	BENCHMARK(measure<forward<autodiff::dual>>)->Name("ad/square/dual");
	BENCHMARK(measure<forward<autodiff::real>>)->Name("ad/square/real");
	BENCHMARK(measure<reverse>)->Name("ad/square/var");
	BENCHMARK(measure<jet>)->Name("ad/square/ceres");
	void shared_camera(benchmark::State& state)
	{
		namespace loss = almond::math::examples::camera_loss;
		auto x = loss::inputs();
		auto error = loss::error(loss::analytical(x), camera_gradient(x));
		if (!(error < 1.e-10))
		{
			state.SkipWithError("Wrong var gradient");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(x);
			auto result = camera_gradient(x);
			benchmark::DoNotOptimize(result);
		}
		state.counters["max_err"] = error;
	}
	BENCHMARK(shared_camera)->Name("ad/camera/var_cold")->UseRealTime();
} // namespace
