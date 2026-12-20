#pragma once

#include <benchmark/benchmark.h>

#include "../examples/camera_loss.hpp"

namespace almond::math::benchmarks
{
	namespace loss = examples::camera_loss;
	using CameraProgram = calculus::reverse::Program<double>;

	template <typename Compute>
	void measure_camera(benchmark::State& state, Compute compute, const CameraProgram* program = nullptr)
	{
		auto x = loss::inputs();
		const auto n = static_cast<std::size_t>(state.range(0));
		std::size_t backward = 0;
		auto check = [&]()
		{
			auto result = compute(x);
			backward = result.backward;
			return loss::error(result, loss::analytical(x));
		};
		auto initial = check();
		auto before = program ? program->statistics() : graph::Statistics{};
		loss::update(x, n, 0.125);
		auto changed = check();
		auto after = program ? program->statistics() : graph::Statistics{};
		loss::update(x, n, -0.125);
		auto restored = check();
		if (!(initial < 1.e-10 && changed < 1.e-10 && restored < 1.e-10))
		{
			state.SkipWithError("Wrong camera value or gradient");
			return;
		}
		double step = -0.125;
		for (auto _ : state)
		{
			step = -step;
			loss::update(x, n, step);
			benchmark::DoNotOptimize(x);
			auto result = compute(x);
			benchmark::DoNotOptimize(result);
		}
		state.counters["max_err"] = std::max({initial, changed, restored});
		if (backward)
			state.counters["backward"] = static_cast<double>(backward);
		if (program)
		{
			auto report = program->optimization_report();
			state.counters["recorded"] = static_cast<double>(report.recorded);
			state.counters["forward"] = static_cast<double>(report.forward);
			state.counters["executed"] = static_cast<double>(after.evaluations - before.evaluations + backward);
			state.counters["recomputed"] = static_cast<double>(after.evaluations - before.evaluations);
			state.counters["hits"] = static_cast<double>(after.hits - before.hits);
			state.counters["bypasses"] = static_cast<double>(after.bypasses - before.bypasses);
			state.counters["evicted"] = static_cast<double>(after.evictions - before.evictions);
			state.counters["peak_bytes"] = static_cast<double>(after.peak_bytes);
		}
	}
} // namespace almond::math::benchmarks
