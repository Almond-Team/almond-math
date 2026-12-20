#include "../tests/cases/forward_provider.hpp"
#include "../tests/cases/providers.hpp"
#include "camera_benchmark.hpp"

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
	using almond::math::benchmarks::measure_camera;
	template <auto Method>
	void shared_camera(benchmark::State& state)
	{
		measure_camera(state, Method);
	}
	void replay_camera(benchmark::State& state)
	{
		measure_camera(state, record_camera(almond::math::examples::camera_loss::inputs()));
	}
	BENCHMARK(shared_camera<camera_gradient>)->Name("ad/camera/var_cold")->Arg(0)->UseRealTime();
	BENCHMARK(shared_camera<camera_forward<autodiff::dual>>)->Name("ad/camera/dual")->Arg(0)->UseRealTime();
	BENCHMARK(shared_camera<camera_forward<autodiff::real>>)->Name("ad/camera/real")->Arg(0)->UseRealTime();
	BENCHMARK(replay_camera)->Name("ad/camera/var_replay")->Arg(0)->Arg(3)->Arg(26)->Arg(256)->Arg(257)->UseRealTime();
} // namespace
