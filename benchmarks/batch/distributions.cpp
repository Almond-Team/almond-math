#include <benchmark/benchmark.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/batch_observation.hpp"
#include "fixtures.hpp"
namespace batch_lab
{
	namespace
	{
		namespace b = am::batch;
		void distribution(benchmark::State& state, Path path, Job job, const std::string& pattern, bool original)
		{
			const auto n = static_cast<std::size_t>(state.range(0));
			Fixture<float> f(n);
			f.prepare(job);
			std::mt19937 rng{137};
			for (std::size_t i = 0; i < n; ++i)
			{
				bool special = false;
				if (pattern == "alternating")
					special = i % 2 == 0;
				if (pattern.starts_with("lane"))
					special = i == static_cast<std::size_t>(pattern.back() - '0');
				if (pattern == "periodic")
					special = i % 10 == 0;
				if (pattern == "grouped")
					special = i % 1000 < 100;
				if (pattern == "random")
					special = rng() % 10 == 0;
				if (pattern == "uniform")
					special = true;
				if (job == Job::native && special)
					f.input[0][i] = 0.f;
				if (job == Job::select)
					f.bits[i] = special;
				if (job == Job::sphere)
					f.input[0][i] = special ? 12.f : 0.f;
			}
			const auto src = *am::StridedSpan<const float>::make(std::span<const float>{f.input[0]}, n);
			const auto dst = *am::StridedSpan<float>::make(std::span{f.output[0]}, n);
			const auto mode = path.width == 4 ? b::RsqrtDispatch::sse_only : b::RsqrtDispatch::automatic;
			constexpr auto native = am::numeric::RsqrtPolicy::native_estimate;
			if (original)
			{
				for (auto _ : state)
				{
					if (!b::rsqrt(src, dst, native, mode))
						throw std::runtime_error("native block failure");
					benchmark::ClobberMemory();
				}
				const auto obs = b::detail::observe(src, dst, native, mode);
				state.counters["native_blocks"] = static_cast<double>(obs.blocks);
				state.counters["scalar_items"] = static_cast<double>(obs.scalar);
				state.counters["mixed_blocks"] = static_cast<double>(obs.mixed);
				state.counters["special_items"] = static_cast<double>(obs.special);
			}
			else
			{
				for (auto _ : state)
				{
					path.f32(job, f.w);
					benchmark::ClobberMemory();
				}
				if (job == Job::native)
				{
					state.counters["repaired_items"] = static_cast<double>(std::ranges::count(f.input[0], 0.f));
					state.counters["scalar_items"] = static_cast<double>(n % path.width);
					state.counters["lane_width"] = static_cast<double>(path.width);
				}
			}
			for (std::size_t i = 0; i < n; ++i)
				if (!f.check(job, i))
					throw std::runtime_error("distribution mismatch at " + std::to_string(i));
			state.SetLabel(std::string(path.name) + (original ? "-blocks" : ""));
		}
		void convert_mask(benchmark::State& state)
		{
			const auto n = static_cast<std::size_t>(state.range(0));
			Fixture<float> f(n);
			for (auto _ : state)
			{
				for (std::size_t i = 0; i < n; ++i)
					f.output[0][i] = f.bits[i] ? 1.f : 0.f;
				benchmark::ClobberMemory();
			}
			for (std::size_t i = 0; i < n; ++i)
				if (f.output[0][i] != (f.bits[i] ? 1.f : 0.f))
					throw std::runtime_error("mask preparation failed");
			state.SetLabel("cpp");
		}
	} // namespace
	void register_distributions(const std::vector<Path>& paths)
	{
		benchmark::RegisterBenchmark("lab/mask/f32/bits/prepare/cpp", convert_mask)
			->Arg(257)
			->Arg(65536)
			->UseRealTime();
		for (const auto& path : paths)
			for (const std::string pattern : {"periodic", "grouped", "random", "uniform", "alternating", "lane0",
			                                  "lane1", "lane2", "lane3", "lane4", "lane5", "lane6", "lane7"})
			{
				for (const auto job : {Job::native, Job::select, Job::sphere})
				{
					if (pattern.starts_with("lane") &&
					    (job != Job::native || static_cast<std::size_t>(pattern.back() - '0') >= path.width))
						continue;
					if (job == Job::native && !path.hardware_estimate)
						continue;
					const auto name = std::string{"lab/"} +
					                  (job == Job::native ? "rsqrt/f32/native/" :
					                   job == Job::sphere ? "sphere/f32/checked/" :
					                                        "select/f32/bits/") +
					                  pattern + "/" + path.name;
					benchmark::RegisterBenchmark(name.c_str(), distribution, path, job, pattern, false)
						->Arg(65536)
						->UseRealTime();
					if (job == Job::native &&
					    (path.name == std::string_view{"sse2"} || path.name == std::string_view{"avx2"}))
						benchmark::RegisterBenchmark((name + "-blocks").c_str(), distribution, path, job, pattern, true)
							->Arg(65536)
							->UseRealTime();
				}
			}
	}
} // namespace batch_lab
