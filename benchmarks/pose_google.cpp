#include <benchmark/benchmark.h>

#include "pose_plan.hpp"
namespace
{
	using namespace almond::math;
	template <bool Cold, bool Cached = false>
	void pose(benchmark::State& state)
	{
		benchmarks::PosePlan plan;
		if constexpr (Cached)
			plan.program.set_budget(plan.program.cache_bytes());
		auto [f, b] = plan.run();
		if (plan.gradient != std::array<double, 6>{-3.75, 4.5, 3, 1, 1, -0.25} || !examples::pose_fit::check())
		{
			state.SkipWithError("Pose mismatch");
			return;
		}
		if constexpr (!Cold)
			std::tie(f, b) = plan.run();
		for (auto _ : state)
		{
			auto run = [](auto& p)
			{
				auto stats = p.run();
				benchmark::DoNotOptimize(stats);
				benchmark::DoNotOptimize(p.gradient);
			};
			if constexpr (Cold)
			{
				benchmarks::PosePlan once;
				run(once);
			}
			else
				run(plan);
		}
		state.counters["forward"] = static_cast<double>(f);
		state.counters["backward"] = static_cast<double>(b);
	}
	template <bool Cold>
	void analytical(benchmark::State& state)
	{
		using namespace examples::pose_fit;
		auto pose = fit()->pose;
		for (auto _ : state)
		{
			if constexpr (Cold)
				pose = fit()->pose;
			benchmark::DoNotOptimize(pose);
			auto o = evaluate(pose).value();
			auto w = o.pullback(linalg::euclidean_covector(o.residual));
			benchmark::DoNotOptimize(w);
		}
	}
	BENCHMARK(pose<false, true>)->Name("algebra/pose/cached")->UseRealTime();
	BENCHMARK(pose<true>)->Name("algebra/pose/record")->UseRealTime();
	BENCHMARK(pose<false>)->Name("algebra/pose/reuse")->UseRealTime();
	BENCHMARK(analytical<true>)->Name("algebra/pose/fit_observe")->UseRealTime();
	BENCHMARK(analytical<false>)->Name("algebra/pose/observe")->UseRealTime();
} // namespace
