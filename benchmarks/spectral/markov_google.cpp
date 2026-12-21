#include <benchmark/benchmark.h>
#include <chrono>

#include "almond/math/markov/diagnostics.hpp"
#include "almond/math/markov/step.hpp"
namespace
{
	using namespace almond::math::markov;
	void trace_cost(benchmark::State& s, unsigned mode, unsigned n)
	{
		Trace x(n);
		Binary chain{7};
		for (auto& v : x)
		{
			chain.advance({123456789, 2}, 1, 2).value();
			v = double(chain.value);
		}
		auto method = mode == 0 ? Correlation::direct : Correlation::fft;
		auto cov = autocovariance(x, method).value();
		auto e = estimate(cov, n).value();
		s.counters["samples"] = double(n);
		s.counters["ess"] = e.ess;
		for (auto _ : s)
		{
			auto t = std::chrono::steady_clock::now();
			auto result = autocovariance(x, method).value();
			benchmark::DoNotOptimize(result);
			s.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
	}
	void trajectory(benchmark::State& s, unsigned mode, unsigned active)
	{
		constexpr unsigned width = 257, steps = 128;
		std::vector<unsigned> idx(width), values(width), time(width);
		std::vector<Binary> aos(width);
		auto run = [&]
		{
			unsigned packed = 0;
			for (unsigned i = 0; i < width; i++)
			{
				values[i] = 0;
				time[i] = 0;
				aos[i] = {i};
				if (mode == 2 && i % active == 0)
					idx[packed++] = i;
			}
			for (unsigned t = 0; t < steps; t++)
				for (unsigned j = 0; j < (mode == 2 ? packed : width); j++)
				{
					auto i = mode == 2 ? idx[j] : j;
					if (mode != 2 && i % active)
						continue;
					if (mode == 0)
						aos[i].advance({123456789, 1}, 1, 2).value();
					else
					{
						Binary a{i, time[i], values[i]};
						a.advance({123456789, 1}, 1, 2).value();
						time[i] = a.step;
						values[i] = a.value;
					}
				}
			benchmark::ClobberMemory();
		};
		run();
		for (unsigned i = 0; i < width; i += active)
		{
			Binary check{i};
			for (unsigned k = 0; k < steps; k++)
				check.advance({123456789, 1}, 1, 2).value();
			if ((mode == 0 ? aos[i].value : values[i]) != check.value)
			{
				s.SkipWithError("invalid chain");
				return;
			}
		}
		double total = double(steps * ((width - 1) / active + 1));
		s.counters["samples"] = total;
		s.counters["ess"] = total * 3 / 17;
		for (auto _ : s)
		{
			auto t = std::chrono::steady_clock::now();
			run();
			s.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
	}
	const auto registration = []
	{
		for (unsigned i = 0; i < 2; ++i)
			for (unsigned n : {64u, 512u, 4096u})
				benchmark::RegisterBenchmark(((i ? "markov/fft/" : "markov/direct/") + std::to_string(n)).c_str(),
				                             trace_cost, i, n)
					->UseManualTime();
		for (unsigned i = 0; i < 3; i++)
			for (unsigned a : {1u, 8u})
				benchmark::RegisterBenchmark(((i == 0 ? "markov/aos/" :
				                               i == 1 ? "markov/soa/" :
				                                        "markov/compact/") +
				                              std::to_string(a))
				                                 .c_str(),
				                             trajectory, i, a)
					->UseManualTime();
		return true;
	}();
} // namespace
