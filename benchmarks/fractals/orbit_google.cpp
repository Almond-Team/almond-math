#include <benchmark/benchmark.h>
#include <memory_resource>
#include <vector>

#include "almond/math/dynamics.hpp"
#include "almond/math/fractals.hpp"
#include "counters.hpp"
namespace
{
	enum class Phase
	{
		prepare,
		advance,
		copy
	};
	void orbit_control(benchmark::State& state, Phase phase)
	{
		using namespace almond::math;
		measure::Resource memory;
		const auto n = static_cast<std::size_t>(state.range(0));
		std::pmr::vector<double> input(n, -2., &memory), output(n, 0., &memory);
		memory.next();
		for (auto _ : state)
		{
			if (phase == Phase::prepare)
			{
				std::pmr::vector<double> temporary(n, -2., &memory);
				benchmark::DoNotOptimize(temporary.data());
			}
			else if (phase == Phase::advance)
			{
				for (std::size_t i = 0; i < n; ++i)
					output[i] = dynamics::iterate(0., input[i], 4, fractals::Quadratic{});
				benchmark::DoNotOptimize(output.data());
			}
			else
			{
				std::pmr::vector<double> snapshot(output, &memory);
				benchmark::DoNotOptimize(snapshot.data());
			}
			benchmark::ClobberMemory();
		}
		const auto count = static_cast<double>(state.iterations());
		state.counters["allocations"] = static_cast<double>(memory.stage.allocations) / count;
		state.counters["peak_bytes"] = static_cast<double>(memory.stage.peak);
		state.counters["copied_values"] = phase == Phase::copy ? static_cast<double>(n) : 0.;
		state.counters["transitions"] = phase == Phase::advance ? static_cast<double>(4 * n) : 0.;
	}
	BENCHMARK_CAPTURE(orbit_control, prepare, Phase::prepare)->Arg(32);
	BENCHMARK_CAPTURE(orbit_control, advance, Phase::advance)->Arg(32);
	BENCHMARK_CAPTURE(orbit_control, copy, Phase::copy)->Arg(32);

	void orbit_step(benchmark::State& state)
	{
		using namespace almond::math;
		double x = 0., p = -.6;
		benchmark::DoNotOptimize(p);
		for (auto _ : state)
		{
			x = fractals::Quadratic{}(x, p, 0);
			benchmark::DoNotOptimize(x);
		}
	}

	void orbit_observe(benchmark::State& state)
	{
		using namespace almond::math::dynamics;
		auto watch = observe<double>(
			{true, true}, std::identity{},
			[](double x)
			{
				return std::abs(x - .5);
			},
			std::minus<>{});
		watch.history.reserve(64);
		for (auto _ : state)
		{
			watch.history.clear();
			for (StepIndex i = 0; i < 64; ++i)
				watch(static_cast<double>(i), i, Stop::budget);
			benchmark::DoNotOptimize(watch);
			benchmark::ClobberMemory();
		}
		state.SetItemsProcessed(64 * state.iterations());
	}

	void orbit_save(benchmark::State& state)
	{
		using namespace almond::math::dynamics;
		auto watch = observe<double>(
			{true, true}, std::identity{},
			[](double x)
			{
				return std::abs(x - .5);
			},
			std::minus<>{});
		const Recurrence map{[](double x, double, StepIndex)
		                     {
								 return x;
							 },
		                     almond::math::fractals::Quadratic{}};
		auto result = trace(
			map, 0., -.6, 63,
			[](double, StepIndex)
			{
				return Criteria{};
			},
			watch);
		for (auto _ : state)
		{
			auto copy = save({1, 1, 1, 1}, 3, result);
			benchmark::DoNotOptimize(copy);
			benchmark::ClobberMemory();
		}
		state.SetBytesProcessed(64 * sizeof(double) * state.iterations());
	}
	BENCHMARK(orbit_step);
	BENCHMARK(orbit_observe);
	BENCHMARK(orbit_save);
} // namespace
