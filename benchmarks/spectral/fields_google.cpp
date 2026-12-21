#include <benchmark/benchmark.h>
#include <chrono>

#include "../../examples/field_regression.hpp"
namespace
{
	using namespace almond::math;
	void heldout(benchmark::State& state, bool depth, unsigned n, unsigned bands, unsigned op)
	{
		examples::FieldRegression f(depth, n, bands);
		if (!f.fit(f.model))
		{
			state.SkipWithError("invalid covariance");
			return;
		}
		auto result = f.predict();
		if (!result)
		{
			state.SkipWithError("invalid posterior");
			return;
		}
		double error = 0, covered = 0, width = 0;
		for (unsigned j = 0; j < f.test; j++)
		{
			double d = result->mean[j] - f.truth[j], hw = 1.95996398454 * std::sqrt(result->latent[j]);
			error += d * d;
			covered += std::abs(d) <= hw;
			width += 2 * hw;
		}
		auto& counters = state.counters;
		counters["rmse"] = std::sqrt(error / f.test);
		counters["coverage"] = covered / f.test;
		counters["interval_width"] = width / f.test;
		counters["model_bytes"] = double(f.model.bytes());
		counters["samples"] = double(op == 2 ? f.test : n);
		for (auto _ : state)
		{
			auto t = std::chrono::steady_clock::now();
			if (op == 0)
			{
				gp::Model m;
				auto ok = f.fit(m);
				benchmark::DoNotOptimize(ok);
			}
			else if (op == 1)
			{
				auto ok = f.model.update(f.obs, f.baseline, f.rev);
				benchmark::DoNotOptimize(ok);
			}
			else
			{
				auto forecast = f.predict();
				benchmark::DoNotOptimize(forecast);
			}
			state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
	}
	const auto registration = []
	{
		for (bool depth : {false, true})
			for (unsigned n : {8u, 32u})
				for (unsigned bands : {2u, 4u})
				{
					unsigned op = 0;
					for (auto name : {"prepare", "update", "predict"})
						benchmark::RegisterBenchmark(("fields/" + std::string(depth ? "depth/" : "light/") +
						                              std::to_string(n) + "/" + std::to_string(bands * bands) + "/" +
						                              name)
						                                 .c_str(),
						                             heldout, depth, n, bands, op++)
							->UseManualTime();
				}
		return true;
	}();
} // namespace
