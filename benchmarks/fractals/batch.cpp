#include <benchmark/benchmark.h>
#include <thread>

#include "../../tests/fractals/workloads.hpp"
#include "almond/math/dynamics/batch.hpp"
#include "almond/math/fractals/power_maps.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::tests::orbits;
	enum class Path
	{
		scalar,
		soa,
		automatic,
		masked,
		compact,
		strided,
		packed,
		pack_stride,
		threads,
		thread_stride
	};
	using C = numbers::Complex<float>;
	using Lane = dynamics::Sample<dynamics::Orbit<C>>;
	using Seed = dynamics::Sample<C>;
	using dynamics::StepIndex;

	struct Workload
	{
		unsigned count;
		std::vector<Seed> padded = std::vector<Seed>(count * 2);
		std::vector<Seed> seeds = std::vector<Seed>(count);
		std::vector<Lane> lanes = std::vector<Lane>(count);
		std::vector<std::size_t> indices = std::vector<std::size_t>(count);
		std::vector<float> x, y, a, b;
		std::vector<float> next_x = std::vector<float>(count), next_y = std::vector<float>(count);
		std::uint64_t candidates{};
		std::vector<unsigned> steps;
		Workload(Work w, unsigned n) : count(n), x(count), y(count), a(count), b(count), steps(count)
		{
			for (std::size_t i = 0; i < count; ++i)
			{
				a[i] = early(w, i) ? 1.f : 0.f;
				b[i] = 1;
				padded[2 * i] = seeds[i] = {i, {a[i], b[i]}};
			}
		}
		void automatic()
		{
			// The arithmetic loop has no loop-carried dependencies, including the tail.
			const auto *re = x.data(), *im = y.data(), *ca = a.data(), *cb = b.data();
			auto *nx = next_x.data(), *ny = next_y.data();
			const unsigned width = count;
			unsigned base = 0;
			for (; width - base >= 64; base += 64)
			{
#ifdef _MSC_VER
#pragma loop(ivdep)
#endif
				for (unsigned j = 0; j < 64; ++j)
				{
					const auto i = base + j;
					nx[i] = re[i] * re[i] - im[i] * im[i] + ca[i];
					ny[i] = re[i] * im[i] + im[i] * re[i] + cb[i];
				}
			}
			for (unsigned i = base; i < width; ++i)
			{
				nx[i] = re[i] * re[i] - im[i] * im[i] + ca[i];
				ny[i] = re[i] * im[i] + im[i] * re[i] + cb[i];
			}
			candidates += count;
		}
		void soa(bool separate)
		{
			candidates = 0;
			std::ranges::fill(x, 0.f);
			std::ranges::fill(y, 0.f);
			std::ranges::fill(steps, 0u);
			for (unsigned k = 0; k < limit; ++k)
			{
				unsigned remaining = 0;
				if (separate)
					automatic();
				for (unsigned i = 0; i < count; ++i)
				{
					const auto re = x[i], im = y[i];
					const bool active = (re * re + im * im <= 4.f);
					if (active)
					{
						x[i] = separate ? next_x[i] : re * re - im * im + a[i];
						y[i] = separate ? next_y[i] : re * im + im * re + b[i];
					}
					steps[i] += active;
					remaining += active;
				}
				if (!remaining)
					break;
			}
		}
		void run(Path path)
		{
			using namespace dynamics;
			const Recurrence map{[](C, C, StepIndex)
			                     {
									 return C{};
								 },
			                     [](C z, C c, StepIndex)
			                     {
									 return z * z + c;
								 }};
			const auto inspect = [](C z, StepIndex)
			{
				return Criteria{false, z.real * z.real + z.imaginary * z.imaginary > 4.f};
			};
			if (path == Path::soa || path == Path::automatic)
			{
				soa(path == Path::automatic);
				return;
			}
			if (path == Path::packed || path == Path::pack_stride)
			{
				const auto stride = path == Path::packed ? 1u : 2u;
				const auto& source = stride == 1 ? seeds : padded;
				for (unsigned i = 0; i < count; ++i)
				{
					a[i] = source[stride * i].value.real;
					b[i] = source[stride * i].value.imaginary;
				}
				soa(true);
				for (unsigned i = 0; i < count; ++i)
				{
					lanes[i] = {source[stride * i].id,
					            Orbit<C>{C{x[i], y[i]}, steps[i], steps[i],
					                     x[i] * x[i] + y[i] * y[i] > 4 ? Stop::escaped : Stop::budget}};
				}
				return;
			}
			if (path == Path::threads || path == Path::thread_stride)
			{
				const auto stride = path == Path::threads ? 1u : 2u;
				const auto& source = stride == 1 ? seeds : padded;
				std::array<std::jthread, 4> workers;
				for (unsigned k = 0; k < 4; ++k)
					workers[k] = std::jthread(
						[&, k]
						{
							for (unsigned i = count * k / 4; i < count * (k + 1) / 4; ++i)
							{
								const auto& seed = source[stride * i];
								lanes[i] = {seed.id, trace(map, C{}, seed.value, limit, inspect)};
							}
						});
				return;
			}
			if (path == Path::scalar)
			{
				for (std::size_t i = 0; i < count; ++i)
					lanes[i] = {i, trace(map, C{}, seeds[i].value, limit, inspect)};
				return;
			}
			const auto& source = path == Path::strided ? padded : seeds;
			const auto in =
				StridedSpan<const Seed>::make(std::span{source}, count, path == Path::strided ? 2 : 1).value();
			const auto out = StridedSpan<Lane>::make(std::span{lanes}, count).value();
			schedule(
				in, out, indices, path == Path::masked ? Schedule::masked : Schedule::compact,
				[&](const Seed& seed)
				{
					return trace(map, C{}, seed.value, 0, inspect);
				},
				[](const Orbit<C>& s)
				{
					return s.stop == Stop::budget && s.index < limit;
				},
				[&](const Seed& seed, Orbit<C>& s)
				{
					dynamics::detail::advance(s, seed.value, s.index + 1, map.step, inspect);
				})
				.value();
		}
		auto check(Path path, Work w) const -> std::uint64_t
		{
			if (path == Path::automatic)
				path = Path::soa;
			std::uint64_t total = 0;
			for (std::size_t i = 0; i < count; ++i)
			{
				const auto& lane = lanes[i];
				const auto result = path == Path::soa ? C{x[i], y[i]} : lane.value.last.value();
				const auto n = path == Path::soa ? steps[i] : lane.value.transitions;
				if (n != (early(w, i) ? 2 : limit) || result != (early(w, i) ? C{1, 3} : C{-1, 1}) ||
				    (path != Path::soa && (lane.id != i || lane.value.stop != (early(w, i) ? dynamics::Stop::escaped :
				                                                                             dynamics::Stop::budget))))
					return 0;
				total += n;
			}
			return total;
		}
	};
	void orbit_batch(benchmark::State& state, Path path)
	{
		const auto w = static_cast<Work>(state.range(0));
		const auto n = static_cast<unsigned>(state.range(1));
		auto expected_steps = [&](unsigned width)
		{
			std::uint64_t total = 0;
			for (unsigned i = 0; i < width; ++i)
				total += early(w, i) ? 2 : limit;
			return total;
		};
		for (unsigned width : {1u, 31u, 32u, 33u, 63u, 64u, 65u, 4095u, 4096u})
		{
			Workload test(w, width);
			test.run(path);
			if (test.check(path, w) != expected_steps(width))
			{
				state.SkipWithError("invalid tail");
				return;
			}
		}
		Workload job(w, n);
		job.run(path);
		if (job.check(path, w) != expected_steps(n))
		{
			state.SkipWithError("invalid orbit fixture");
			return;
		}
		for (auto _ : state)
		{
			job.run(path);
			benchmark::DoNotOptimize(job);
			benchmark::ClobberMemory();
		}
		const auto total = job.check(path, w);
		if (total != expected_steps(n))
			state.SkipWithError("wrong orbit result");
		state.counters["transitions"] = static_cast<double>(total);
		state.counters["candidates"] = static_cast<double>(job.candidates ? job.candidates : total);
		state.counters["active_fraction"] = double(total) / (n * limit);
		state.counters["packed_lanes"] = path == Path::packed || path == Path::pack_stride ? double(n) : 0.;
		state.counters["workspace_bytes"] = path == Path::compact || path == Path::masked || path == Path::strided ?
		                                        n * sizeof(size_t) :
		                                    path == Path::soa ? n * 5 * sizeof(float) :
		                                    job.candidates    ? n * 7 * sizeof(float) :
		                                                        0.;
		state.SetItemsProcessed(static_cast<std::int64_t>(total) * state.iterations());
	}
	BENCHMARK_CAPTURE(orbit_batch, automatic, Path::automatic)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, scalar, Path::scalar)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, soa, Path::soa)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, masked, Path::masked)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, compact, Path::compact)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, strided, Path::strided)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, packed, Path::packed)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, pack_stride, Path::pack_stride)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, threads, Path::threads)->ArgsProduct({{0, 1, 2}, {65, 4097}})->UseRealTime();
	BENCHMARK_CAPTURE(orbit_batch, thread_stride, Path::thread_stride)
		->ArgsProduct({{0, 1, 2}, {65, 4097}})
		->UseRealTime();
} // namespace
