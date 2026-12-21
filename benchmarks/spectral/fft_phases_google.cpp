#include <benchmark/benchmark.h>

#include "fft_phases.hpp"
namespace fft_controls
{
	namespace
	{
		enum class Phase
		{
			direct,
			prepare,
			first,
			repeat,
			total
		};
		void measure(benchmark::State& state, Kind kind, Phase phase)
		{
			Fixture data(kind, static_cast<std::size_t>(state.range(0)));
			tests::numerical::Counts counts{};
			tests::numerical::Workspace memory(counts);
			auto p = data.prepare(memory);
			const auto alloc = counts.allocations;
			const auto error = data.check(p);
			if (!(error < 1e-9) || (!data.fitting() && alloc != counts.allocations))
			{
				state.SkipWithError("invalid FFT output or execution allocation");
				return;
			}
			state.counters["max_error"] = error;
			state.counters["workspace_bytes"] = double(p.work.size() * sizeof(C));
			state.counters["plan_peak_bytes"] = double(counts.peak);
			state.counters["pmr_calls"] =
				double(phase == Phase::direct                          ? 0 :
				       phase == Phase::first || phase == Phase::repeat ? counts.allocations - alloc :
				                                                         counts.allocations);
			auto& resource = *std::pmr::get_default_resource();
			using Clock = std::chrono::steady_clock;
			for (auto _ : state)
			{
				if (phase == Phase::first)
				{
					auto fresh = data.prepare(resource);
					auto start = Clock::now();
					data.run(fresh);
					benchmark::ClobberMemory();
					state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
					continue;
				}
				auto start = Clock::now();
				if (phase == Phase::direct)
					data.direct();
				else if (phase == Phase::prepare)
				{
					auto fresh = data.prepare(resource);
					benchmark::DoNotOptimize(fresh);
					state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
					continue;
				}
				else if (phase == Phase::repeat)
					data.run(p);
				else
				{
					auto fresh = data.prepare(resource);
					data.run(fresh);
				}
				benchmark::ClobberMemory();
				state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
			}
		}
		const auto registered = []
		{
			for (std::size_t i = 0; i < names.size(); i++)
			{
				auto k = static_cast<Kind>(i);
				unsigned j = 0;
				for (auto name : {"direct", "prepare", "first", "repeat", "total"})
				{
					auto phase = static_cast<Phase>(j++);
					if ((k == Kind::fit_roots || k == Kind::fit_lobatto) && phase != Phase::direct &&
					    phase != Phase::total)
						continue;
					auto b = benchmark::RegisterBenchmark(("fourier/" + std::string{names[i]} + "/" + name).c_str(),
					                                      measure, k, phase)
					             ->UseManualTime();
					for (int n : {4, 8, 16, 32, 64, 127, 256, 512})
						b->Arg(n);
				}
			}
			return true;
		}();
	} // namespace
} // namespace fft_controls
