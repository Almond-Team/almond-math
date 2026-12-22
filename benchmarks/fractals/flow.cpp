#include <benchmark/benchmark.h>

#include "almond/math/dynamics/flows.hpp"

namespace
{
	using namespace almond::math;
	using namespace dynamics;
	void measure(benchmark::State& state, int mode)
	{
		using V = linalg::Vec3<double>;
		std::array<Sample<V>, 32> seeds;
		std::array<double, 64> times;
		for (size_t i = 0; i < 32; ++i)
			seeds[i] = {i, linalg::make_vec(1. + i * .001, 1., 1.)};
		for (size_t i = 0; i < 64; ++i)
			times[i] = .01 * (i + 1);
		std::vector<V> points;
		points.reserve(2048);
		auto run = [&](std::span<const Sample<V>> s)
		{
			auto r = ensemble<double, V>(s, 0., times, Lorenz{}, {},
			                             [&](auto, auto, V p)
			                             {
											 points.push_back(p);
										 });
			if (r.failed)
				state.SkipWithError("ODE");
			return r;
		};
		auto ref = run(seeds);
		state.counters["eval"] = mode == 2 ? 0. : double(ref.evaluations);
		state.counters["accepted"] = mode == 2 ? 0. : double(ref.accepted);
		state.counters["rejected"] = mode == 2 ? 0. : double(ref.rejected);
		auto project = [&]()
		{
			double s = 0;
			for (auto& p : points)
				s += .8 * p[0] + .6 * p[2] + p[1];
			return s;
		};
		double sum = project();
		for (auto _ : state)
		{
			if (mode != 2)
			{
				points.clear();
				if (!mode)
					run(seeds);
				else
					for (auto& seed : seeds)
						run({&seed, 1});
			}
			benchmark::ClobberMemory();
			auto s = project();
			benchmark::DoNotOptimize(s);
			if (s != sum)
				state.SkipWithError("projection");
		}
	}
	BENCHMARK_CAPTURE(measure, ensemble, 0)->Name("flow/ensemble");
	BENCHMARK_CAPTURE(measure, individual, 1)->Name("flow/individual");
	BENCHMARK_CAPTURE(measure, reproject, 2)->Name("flow/reproject");
} // namespace
