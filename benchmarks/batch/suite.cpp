#include <benchmark/benchmark.h>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/batch_cpu.hpp"
#include "../../src/batch_layout.hpp"
#include "checks.hpp"
#include "fixtures.hpp"
#ifdef ALMOND_BATCH_BASELINE
#include "baseline.hpp"
#endif
namespace batch_lab
{
	namespace
	{
		struct Case
		{
			Job job;
			const char* name;
			const char* policy;
		};
		constexpr Case cases[] = {{Job::xyz, "xyz", "strict"},          {Job::root, "rsqrt", "strict"},
		                          {Job::portable, "rsqrt", "portable"}, {Job::native, "rsqrt", "native"},
		                          {Job::length, "length", "strict"},    {Job::normalize, "normalize", "checked"},
		                          {Job::compare, "compare", "bits"},    {Job::select, "select", "bits"},
		                          {Job::sphere, "sphere", "checked"},   {Job::unorm8, "unorm8", "bits"},
		                          {Job::snorm8, "snorm8", "bits"},      {Job::unorm16, "unorm16", "bits"},
		                          {Job::snorm16, "snorm16", "bits"}};
		template <class T>
		void verify(const Fixture<T>& f, Case c, Path path)
		{
			for (std::size_t i = 0; i < f.w.count; ++i)
			{
				if (!f.check(c.job, i))
				{
					std::fprintf(stderr,
					             "Incorrect %s/%s/%s at %zu of %zu input %.17g %.17g %.17g %.17g output %.17g %.17g "
					             "%.17g word %u\n",
					             c.name, c.policy, path.name, i, f.w.count, static_cast<double>(f.input[0][i]),
					             static_cast<double>(f.input[1][i]), static_cast<double>(f.input[2][i]),
					             static_cast<double>(f.input[3][i]), static_cast<double>(f.output[0][i]),
					             static_cast<double>(f.output[1][i]), static_cast<double>(f.output[2][i]), f.words[i]);
					throw std::runtime_error("batch candidate failed its reference");
				}
			}
		}
		template <class T>
		void evaluate(benchmark::State& state, Case c, Path path)
		{
			const auto n = static_cast<std::size_t>(state.range(0));
			Fixture<T> f(n);
			f.prepare(c.job);
			const auto execute = kernel<T>(path);
			for (auto _ : state)
			{
				execute(c.job, f.w);
				benchmark::ClobberMemory();
			}
			verify(f, c, path);
			state.SetLabel(path.name);
			// Logical channel bytes, excluding shared coefficients and temporary buffers.
			const auto bytes = [](Job job) -> std::size_t
			{
				switch (job)
				{
					case Job::xyz:
						return 6 * sizeof(T);
					case Job::length:
						return 4 * sizeof(T);
					case Job::normalize:
						return 6 * sizeof(T) + 4;
					case Job::select:
						return 3 * sizeof(T) + sizeof(bool);
					case Job::compare:
						return 3 * sizeof(T);
					case Job::sphere:
						return 5 * sizeof(T);
					case Job::unorm8:
					case Job::snorm8:
						return 6 * sizeof(T);
					case Job::unorm16:
					case Job::snorm16:
						return 4 * sizeof(T);
					default:
						return 2 * sizeof(T);
				}
			};
			state.counters["bytes_per_element"] = static_cast<double>(bytes(c.job));
			if (path.width > 1)
			{
				const auto width = c.job >= Job::unorm8 ? path.packing_width : path.width / (sizeof(T) == 8 ? 2 : 1);
				state.counters["lane_width"] = static_cast<double>(width);
				state.counters["tail_items"] = static_cast<double>(n % width);
			}
		}
		template <class T, bool Original = false>
		void public_xyz(benchmark::State& state)
		{
			Fixture<T> f(static_cast<std::size_t>(state.range(0)));
			const auto in = f.source();
			const auto out = f.destination();
			const auto map = f.map();
			for (auto _ : state)
			{
#ifdef ALMOND_BATCH_BASELINE
				if constexpr (Original)
				{
					if (!am::baseline::transform_points(map, in, out))
						throw std::runtime_error("baseline rejected");
				}
				else
#endif
				{
					if (!am::batch::transform_points(map, in, out))
						throw std::runtime_error("batch rejected");
				}
				benchmark::ClobberMemory();
			}
			verify(f, cases[0], cpp());
			state.SetLabel(Original ? "baseline" : "public");
			state.counters["bytes_per_element"] = 6 * sizeof(T);
		}
		void complete(benchmark::State& state, Path path, auto scalar)
		{
			using T = decltype(scalar);
			namespace d = am::batch::detail;
			Fixture<T> f(static_cast<std::size_t>(state.range(0)));
			const auto src = f.source();
			const auto dst = f.destination();
			const auto map = f.map();
			const auto execute = kernel<T>(path);
			for (auto _ : state)
			{
				const auto read = d::prepare_input(src);
				const auto write = d::prepare_output(dst);
				if (read.size != write.size || d::classify_layout(read, write, true) != d::Layout::dense)
					throw std::runtime_error("expected dense views");
				Work<T> w{};
				w.count = read.size;
				std::copy_n(read.channels.begin(), 3, w.input.begin());
				w.output = write.channels;
				for (std::size_t r = 0; r < 3; ++r)
				{
					for (std::size_t c = 0; c < 3; ++c)
						w.rows[r][c] = map.linear(r, c);
					w.rows[r][3] = map.translation.coordinates()[r];
				}
				execute(Job::xyz, w);
				benchmark::ClobberMemory();
			}
			verify(f, cases[0], path);
			state.SetLabel(path.name);
			state.counters["bytes_per_element"] = 6 * sizeof(T);
		}
		void sizes(auto* item)
		{
			for (auto n : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 257, 1024, 65536, 2097152})
				item->Arg(n);
			item->UseRealTime();
		}
		template <class T>
		void register_type(const std::vector<Path>& paths)
		{
			const std::string type = sizeof(T) == 4 ? "f32" : "f64";
			sizes(benchmark::RegisterBenchmark(("lab/xyz/" + type + "/strict/soa/public").c_str(), public_xyz<T>));
#ifdef ALMOND_BATCH_BASELINE
			sizes(benchmark::RegisterBenchmark(("lab/xyz/" + type + "/strict/soa/baseline").c_str(),
			                                   public_xyz<T, true>));
#endif
			for (auto path : paths)
			{
				check_actions<T>(path);
				benchmark::RegisterBenchmark(("lab/full/" + type + "/strict/soa/" + path.name).c_str(), complete<T>,
				                             path, T{})
					->Arg(8)
					->Arg(257)
					->Arg(65536)
					->UseRealTime();
			}
			for (auto path : paths)
				for (auto c : cases)
				{
					if (sizeof(T) != 4 && (c.job == Job::portable || c.job == Job::native || c.job >= Job::unorm8))
						continue;
					if (c.job == Job::native && !path.hardware_estimate)
						continue;
					for (const auto n : {0U, 1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 15U, 16U, 17U, 257U})
					{
						Fixture<T> check(n);
						check.prepare(c.job, c.job != Job::xyz);
						if (c.job == Job::sphere && n % 2)
						{
							std::swap(check.w.planes[4], check.w.planes[5]);
							std::swap(check.planes.planes[4], check.planes.planes[5]);
						}
						guarded_call(path, c.job, check);
						verify(check, c, path);
					}
					const auto key = std::string{"lab/"} + c.name + "/" + type + "/" + c.policy + "/soa/" + path.name;
					sizes(benchmark::RegisterBenchmark(key.c_str(), evaluate<T>, c, path));
				}
		}
	} // namespace
	void register_distributions(const std::vector<Path>& paths);
	void register_layouts(const std::vector<Path>& paths);
	auto record_selection(const std::string& id, auto factory) -> Path
	{
		using Clock = std::chrono::steady_clock;
		auto start = Clock::now();
		auto path = factory();
		const auto first = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
		start = Clock::now();
		for (int i = 0; i < 10000; ++i)
			benchmark::DoNotOptimize(factory());
		const auto repeat = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / 10000;
		benchmark::AddCustomContext(id + "_selection_ns_first_mean",
		                            std::to_string(first) + "/" + std::to_string(repeat));
		benchmark::AddCustomContext(id + "_float_lanes", std::to_string(path.width));
		return path;
	}
	void register_candidates()
	{
#ifdef ALMOND_SPECTRAL_CONTROLS
		const auto scalar = scalar_xyz();
		sizes(benchmark::RegisterBenchmark("lab/xyz/f32/strict/soa/scalar", evaluate<float>, cases[0], scalar));
#endif
		std::vector<Path> paths{cpp(), sse2()};
		if (am::batch::detail::cpu().wide_profile())
			paths.push_back(avx2());
#ifdef ALMOND_BATCH_HIGHWAY
		paths.push_back(record_selection("highway", highway_dynamic));
		paths.push_back(highway());
		if (highway_wide())
			paths.push_back(highway_avx());
#endif
#ifdef ALMOND_BATCH_XSIMD
		paths.push_back(record_selection("xsimd", xsimd_dynamic));
		paths.push_back(xsimd_sse());
		if (am::batch::detail::cpu().wide_profile())
			paths.push_back(xsimd_avx());
#endif
		register_type<float>(paths);
		register_type<double>(paths);
		register_distributions(paths);
		register_layouts(paths);
	}
} // namespace batch_lab
