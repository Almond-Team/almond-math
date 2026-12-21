#include <benchmark/benchmark.h>

#include "surface_spin_cases.hpp"
namespace
{
	using namespace almond::math::benchmarks;
	template <int Mode>
	void surface_edit(benchmark::State& state)
	{
		EditCase c;
		if (!c.valid())
		{
			state.SkipWithError("Wrong residual");
			return;
		}
		for (auto _ : state)
		{
			if constexpr (Mode == 0)
			{
				auto r = c.assemble();
				benchmark::DoNotOptimize(r);
			}
			if constexpr (Mode == 1)
			{
				auto r = minimize(c.pencil).value();
				benchmark::DoNotOptimize(r);
			}
			if constexpr (Mode == 2)
			{
				auto r = signed_spectrum(c.pencil).value();
				benchmark::DoNotOptimize(r);
			}
			if constexpr (Mode == 3)
			{
				auto r = c.integrate();
				benchmark::DoNotOptimize(r);
			}
			if constexpr (Mode == 4)
			{
				auto r = c.plan.project(c.c, c.edges.edges).value();
				benchmark::DoNotOptimize(r);
			}
		}
		state.counters["H_nnz"] = static_cast<double>(c.pencil.h.nnz());
		state.counters["iterations"] = static_cast<double>(c.field.iterations);
	}
} // namespace
BENCHMARK(surface_edit<0>)->Name("geometry/edit/pencil");
BENCHMARK(surface_edit<1>)->Name("geometry/edit/minimum");
BENCHMARK(surface_edit<2>)->Name("geometry/edit/signed");
BENCHMARK(surface_edit<3>)->Name("geometry/edit/integrate");
BENCHMARK(surface_edit<4>)->Name("geometry/edit/project");

#include "metric_cases.hpp"
namespace
{
	template <int Mode>
	void metric_stage(benchmark::State& state)
	{
		MetricCase c(Mode == 3);
		auto check = c.run();
		if (!c.valid(check))
		{
			state.SkipWithError("Wrong length, class or stationarity");
			return;
		}
		for (auto _ : state)
		{
			if constexpr (Mode == 0)
			{
				auto r = c.prepare();
				benchmark::DoNotOptimize(r);
			}
			if constexpr (Mode == 1)
			{
				auto r = c.energy();
				benchmark::DoNotOptimize(r);
			}
			if constexpr (Mode >= 2)
			{
				auto r = c.run();
				benchmark::DoNotOptimize(r);
			}
		}
		state.counters["factors"] = static_cast<double>(check.optimization.factorizations);
		state.counters["projections"] = static_cast<double>(check.optimization.projections);
		state.counters["max_err"] = check.quality.components[0].maximum;
	}
} // namespace
BENCHMARK(metric_stage<0>)->Name("geometry/metric/prepare");
BENCHMARK(metric_stage<1>)->Name("geometry/metric/energy");
BENCHMARK(metric_stage<2>)->Name("geometry/metric/solve");
BENCHMARK(metric_stage<3>)->Name("geometry/metric/feedback");
