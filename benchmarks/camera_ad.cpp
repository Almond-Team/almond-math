#include <chrono>

#include "camera_benchmark.hpp"

namespace
{
	namespace loss = almond::math::examples::camera_loss;
	namespace g = almond::math::geometry;
	namespace ad = almond::math::calculus;
	using Camera = g::frame::View;
	template <bool Joint>
	void camera(benchmark::State& state)
	{
		auto p = g::Point<double, Camera>{almond::math::linalg::make_vec<double, Camera>(2., -1., 4.)};
		auto projection = g::perspective_intrinsics<loss::convention>(loss::camera, 3., 6.).value();
		auto target = almond::math::linalg::make_vec<double, g::ScreenFrame<loss::convention, Camera>>(10., 24.);
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(p);
			if constexpr (Joint)
			{
				auto result = g::observe<loss::convention>(loss::camera, 3., 6., p, loss::viewport, target).value();
				benchmark::DoNotOptimize(result);
			}
			else
			{
				auto result = g::project_with_jacobian(projection, p, loss::viewport).value();
				benchmark::DoNotOptimize(result);
			}
		}
	}
	using almond::math::benchmarks::measure_camera;
	template <auto Method>
	void direct(benchmark::State& state)
	{
		measure_camera(state, Method);
	}
	template <ad::reverse::Optimization Level>
	void cold(benchmark::State& state)
	{
		measure_camera(state,
		               [](const loss::Inputs& x)
		               {
						   auto program = loss::prepare(Level);
						   return loss::reverse(program, x);
					   });
	}
	// Time the stage itself. Destruction and the surrounding stages stay outside this interval.
	using Clock = std::chrono::steady_clock;
	template <bool Reserved>
	void record_camera(benchmark::State& state)
	{
		const auto capacity = []()
		{
			ad::reverse::Tape<double> tape;
			(void)loss::record(tape);
			return tape.size();
		}();
		for (auto _ : state)
		{
			const auto start = Clock::now();
			ad::reverse::Tape<double> tape;
			if constexpr (Reserved)
				tape.reserve(capacity);
			auto output = loss::record(tape);
			benchmark::DoNotOptimize(output);
			benchmark::ClobberMemory();
			state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
		}
	}

	template <ad::reverse::Optimization Level>
	void finalize_camera(benchmark::State& state)
	{
		ad::reverse::Tape<double> tape;
		auto output = loss::record(tape);
		auto x = loss::inputs();
		auto check = tape.freeze({output}, Level);
		if (!(loss::error(loss::reverse(check, x), loss::analytical(x)) < 1.e-10))
		{
			state.SkipWithError("Wrong camera program");
			return;
		}
		for (auto _ : state)
		{
			const auto start = Clock::now();
			auto program = tape.freeze({output}, Level);
			benchmark::DoNotOptimize(program);
			benchmark::ClobberMemory();
			state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
		}
	}
	BENCHMARK(record_camera<false>)->Name("ad/camera/record")->UseManualTime();
	BENCHMARK(record_camera<true>)->Name("ad/camera/reserved_record")->UseManualTime();
	BENCHMARK(finalize_camera<ad::reverse::Optimization::none>)->Name("ad/camera/raw_finalize")->UseManualTime();
	BENCHMARK(finalize_camera<ad::reverse::Optimization::arithmetic>)->Name("ad/camera/finalize")->UseManualTime();
	enum class Method
	{
		raw_plan,
		raw_cache,
		workspace,
		plan,
		cache,
		incremental
	};
	template <Method Mode>
	void shared(benchmark::State& state)
	{
		using ad::reverse::Optimization;
		constexpr bool raw = Mode == Method::raw_plan || Mode == Method::raw_cache;
		auto p = loss::prepare(raw ? Optimization::none : Optimization::arithmetic);
		ad::reverse::Workspace<double> workspace;
		if constexpr (Mode == Method::cache || Mode == Method::raw_cache || Mode == Method::workspace)
			p.set_budget(p.cache_bytes());
		if constexpr (Mode == Method::incremental)
			p.set_budget(p.cache_bytes(), ad::reverse::CachePolicy::incremental);
		measure_camera(
			state,
			[&](const loss::Inputs& x)
			{
				if constexpr (Mode == Method::workspace)
					return loss::reverse(p, x, workspace);
				else
					return loss::reverse(p, x);
			},
			&p);
	}
	BENCHMARK(camera<false>)->Name("ad/camera/point")->UseRealTime();
	BENCHMARK(camera<true>)->Name("ad/camera/joint")->UseRealTime();
	BENCHMARK(direct<loss::analytical>)->Name("ad/camera/direct")->Arg(0)->UseRealTime();
	BENCHMARK(direct<loss::forward<4>>)->Name("ad/camera/jet4")->Arg(0)->UseRealTime();
	BENCHMARK(shared<Method::plan>)->Name("ad/camera/plan")->Arg(0)->Arg(3)->Arg(26)->Arg(256)->Arg(257)->UseRealTime();
	BENCHMARK(shared<Method::cache>)
		->Name("ad/camera/cache")
		->Arg(0)
		->Arg(3)
		->Arg(26)
		->Arg(256)
		->Arg(257)
		->UseRealTime();
	BENCHMARK(direct<loss::forward<1>>)->Name("ad/camera/jet1")->Arg(0)->UseRealTime();
	BENCHMARK(shared<Method::raw_plan>)
		->Name("ad/camera/raw_plan")
		->Arg(0)
		->Arg(3)
		->Arg(26)
		->Arg(256)
		->Arg(257)
		->UseRealTime();
	BENCHMARK(shared<Method::raw_cache>)
		->Name("ad/camera/raw_cache")
		->Arg(0)
		->Arg(3)
		->Arg(26)
		->Arg(256)
		->Arg(257)
		->UseRealTime();
	BENCHMARK(cold<ad::reverse::Optimization::none>)->Name("ad/camera/raw_cold")->Arg(0)->UseRealTime();
	BENCHMARK(cold<ad::reverse::Optimization::arithmetic>)->Name("ad/camera/cold")->Arg(0)->UseRealTime();
	BENCHMARK(shared<Method::workspace>)
		->Name("ad/camera/workspace")
		->Arg(0)
		->Arg(3)
		->Arg(26)
		->Arg(256)
		->Arg(257)
		->UseRealTime();
	BENCHMARK(shared<Method::incremental>)
		->Name("ad/camera/incremental")
		->Arg(0)
		->Arg(3)
		->Arg(26)
		->Arg(256)
		->Arg(257)
		->UseRealTime();
} // namespace
