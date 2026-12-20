#include <benchmark/benchmark.h>

#include "../examples/camera_loss.hpp"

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
	enum class Method
	{
		analytic,
		jet,
		plan,
		cache
	};
	template <Method Mode>
	void shared(benchmark::State& state)
	{
		auto p = loss::prepare();
		if constexpr (Mode == Method::cache)
			p.set_budget(1 << 20);
		auto x = loss::inputs();
		auto n = static_cast<std::size_t>(state.range(0));
		auto compute = [&]()
		{
			if constexpr (Mode == Method::analytic)
				return loss::analytical(x);
			else if constexpr (Mode == Method::jet)
				return loss::forward<4>(x);
			else
				return loss::reverse(p, x);
		};
		auto baseline = compute();
		auto stats = p.statistics();
		loss::update(x, n, 0.125);
		auto next = compute();
		auto changed = p.statistics();
		auto error = loss::error(next, loss::analytical(x));
		loss::update(x, n, -0.125);
		if (!(error < 1.e-10 && loss::error(baseline, loss::analytical(x)) < 1.e-10))
		{
			state.SkipWithError("Wrong camera gradient");
			return;
		}
		double step = 0.125;
		for (auto _ : state)
		{
			step = -step;
			loss::update(x, n, step);
			benchmark::DoNotOptimize(x);
			auto r = compute();
			benchmark::DoNotOptimize(r);
		}
		state.counters["max_err"] = error;
		state.counters["recomputed"] = static_cast<double>(changed.evaluations - stats.evaluations);
		state.counters["hits"] = static_cast<double>(changed.hits - stats.hits);
		state.counters["evicted"] = static_cast<double>(changed.evictions - stats.evictions);
		state.counters["peak_bytes"] = static_cast<double>(changed.peak_bytes);
	}
	BENCHMARK(camera<false>)->Name("ad/camera/point")->UseRealTime();
	BENCHMARK(camera<true>)->Name("ad/camera/joint")->UseRealTime();
	BENCHMARK(shared<Method::analytic>)->Name("ad/camera/direct")->Arg(0)->UseRealTime();
	BENCHMARK(shared<Method::jet>)->Name("ad/camera/jet4")->Arg(0)->UseRealTime();
	BENCHMARK(shared<Method::plan>)->Name("ad/camera/plan")->Arg(0)->Arg(3)->Arg(26)->Arg(256)->Arg(257)->UseRealTime();
	BENCHMARK(shared<Method::cache>)
		->Name("ad/camera/cache")
		->Arg(0)
		->Arg(3)
		->Arg(26)
		->Arg(256)
		->Arg(257)
		->UseRealTime();
} // namespace
