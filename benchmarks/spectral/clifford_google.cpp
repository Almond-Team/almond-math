#include <benchmark/benchmark.h>
#include <chrono>

#include "almond/math/experimental/clifford/fourier/transform.hpp"

namespace
{
	namespace cf = almond::math::experimental::clifford;
	void run(benchmark::State& state, bool mixed, unsigned n, unsigned op)
	{
		auto plan = cf::Plan::make(n).value();
		std::vector<cf::Pair> scratch(plan.scratch_size());
		std::vector<cf::Channels> packed(n);
		cf::Image x(n), y(n);
		for (unsigned i = 0; i < n; ++i)
		{
			for (unsigned k = 0; k < (mixed ? 8u : 1u); ++k)
				x[i][k] = std::sin((i + 7 * k) * .21);
			packed[i] = cf::pack(x[i]);
		}
		auto oracle = plan.direct(x).value();
		plan.execute(x, y, scratch).value();
		double error = 0;
		for (unsigned i = 0; i < n; ++i)
			for (unsigned k = 0; k < 8; ++k)
			{
				double d = oracle[i][k] - y[i][k];
				error += d * d;
			}
		state.counters["samples"] = n;
		state.counters["rmse"] = std::sqrt(error / (8 * n));
		state.counters["workspace_bytes"] = op == 1 ? double(scratch.size() * sizeof(cf::Pair)) : 0.;
		if (!(error < 1e-18))
		{
			state.SkipWithError("Wrong Clifford spectrum");
			return;
		}
		for (auto _ : state)
		{
			auto t = std::chrono::steady_clock::now();
			switch (op)
			{
				case 0:
					{
						auto value = plan.direct(x);
						benchmark::DoNotOptimize(value);
						break;
					}
				case 1:
					plan.execute(x, y, scratch).value();
					break;
				case 2:
					for (unsigned i = 0; i < n; ++i)
						packed[i] = cf::pack(x[i]);
					break;
				default:
					for (unsigned i = 0; i < n; ++i)
						y[i] = cf::unpack(packed[i]);
					break;
			}
			benchmark::ClobberMemory();
			state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
	}
	const auto registration = []
	{
		for (bool mixed : {false, true})
			for (unsigned n : {16u, 64u})
			{
				unsigned op = 0;
				for (auto name : {"direct", "fft", "pack", "unpack"})
					benchmark::RegisterBenchmark(
						("clifford/" + std::string(name) + (mixed ? "/mixed/" : "/scalar/") + std::to_string(n))
							.c_str(),
						run, mixed, n, op++)
						->UseManualTime();
			}
		return true;
	}();
} // namespace
