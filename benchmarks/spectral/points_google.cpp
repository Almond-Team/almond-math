#include <benchmark/benchmark.h>
#include <chrono>

#include "../../tests/cases/blue_tile.hpp"
#include "almond/math/stochastic/power.hpp"
namespace
{
	namespace st = almond::math::stochastic;
	void cloud(benchmark::State& s, unsigned mode, unsigned side)
	{
		double length = double(side) / 8;
		st::Box box{length, length, st::Edge::periodic};
		unsigned target = side * side;
		auto candidates = st::fixed_count(box, target * 16, {123456789, 2}).value();
		auto sample = st::disk(box, candidates, .08, target, candidates.size()).value();
		auto x = sample.points;
		if (mode == 3)
			x = st::poisson(box, 64, {123456789, 0}).value();
		if (mode == 4)
		{
			auto tile = almond::math::tests::cases::blue_tile();
			x.clear();
			for (unsigned i = 0; i < 256; i++)
				if (tile[i] < 64)
					x.push_back(almond::math::linalg::make_vec((double(i % 16) + .5) / 16, (double(i / 16) + .5) / 16));
		}
		if (mode == 5)
		{
			x.clear();
			for (unsigned i = 0; i < 64; i++)
				x.push_back(almond::math::linalg::make_vec((double(i % 8) + .5) / 8, (double(i / 8) + .5) / 8));
		}
		auto check = st::pairs(box, x, .08).value();
		if (sample.exhausted || (mode < 3 && check.pairs))
		{
			s.SkipWithError("invalid exclusion");
			return;
		}
		auto power = st::power(box, x, side * 2uz, st::Taper::box).value();
		auto& c = s.counters;
		c["samples"] = double(x.size());
		c["density"] = double(x.size()) / (length * length);
		c["trials"] = mode < 3 ? double(sample.attempts) : 0;
		c["reject"] = mode < 3 ? 1. - double(x.size()) / double(sample.attempts) : 0;
		c["pair_count"] = double(check.pairs);
		c["grid_bytes"] = mode < 3 ? double(sample.bytes) : 0;
		c["fft_work_bytes"] = double(power.workspace);
		c["bin_width"] = 1 / length;
		for (unsigned i = 1; i <= 8; i++)
			c["power_" + std::to_string(i)] = power.radial[i];
		for (auto _ : s)
		{
			auto t = std::chrono::steady_clock::now();
			if (mode == 0)
			{
				auto result = st::disk(box, candidates, .08, target, candidates.size());
				benchmark::DoNotOptimize(result);
			}
			else if (mode == 1)
			{
				auto result = st::pairs(box, x, .08);
				benchmark::DoNotOptimize(result);
			}
			else
			{
				auto result = st::power(box, x, side * 2uz, st::Taper::box);
				benchmark::DoNotOptimize(result);
			}
			s.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
		}
	}
	const auto registration = []
	{
		unsigned i = 0;
		for (auto name : {"disk", "pairs", "spectrum", "poisson", "blue", "lattice"})
		{
			for (unsigned n : {8u, 16u, 32u})
				if (i < 3 || n == 8)
					benchmark::RegisterBenchmark(("points/" + std::string{name} + "/" + std::to_string(n)).c_str(),
					                             cloud, i, n)
						->UseManualTime();
			i++;
		}
		return true;
	}();
} // namespace
