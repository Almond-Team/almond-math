#include <benchmark/benchmark.h>

#include "discrete_cases.hpp"
namespace
{
	using namespace almond::math::benchmarks;
	enum class Stage
	{
		assemble,
		analysis,
		factor,
		apply,
		solve
	};
	template <Stage S>
	void sparse_stage(benchmark::State& state)
	{
		SparseCase c;
		if (!c.valid())
		{
			state.SkipWithError("Wrong residual or invalid reuse");
			return;
		}
		bool flip = false;
		for (auto _ : state)
		{
			flip = !flip;
			if constexpr (S == Stage::assemble)
			{
				auto a = c.assemble();
				benchmark::DoNotOptimize(a);
			}
			if constexpr (S == Stage::analysis)
			{
				sp::Plan p;
				p.analyze(c.matrix).value();
				benchmark::DoNotOptimize(p);
			}
			if constexpr (S == Stage::factor)
			{
				c.plan.factor(flip ? c.updated : c.matrix).value();
				benchmark::DoNotOptimize(c.plan);
			}
			if constexpr (S == Stage::apply)
			{
				auto y = c.matrix.apply(c.rhs).value();
				benchmark::DoNotOptimize(y);
			}
			if constexpr (S == Stage::solve)
			{
				c.rhs[0] = flip ? 1 : 2;
				auto y = c.plan.solve(c.rhs, c.work).value();
				benchmark::DoNotOptimize(y);
			}
		}
		state.counters["nnz"] = static_cast<double>(c.matrix.nnz());
	}
} // namespace
BENCHMARK(sparse_stage<Stage::assemble>)->Name("geometry/sparse/assemble");
BENCHMARK(sparse_stage<Stage::analysis>)->Name("geometry/sparse/analyze");
BENCHMARK(sparse_stage<Stage::factor>)->Name("geometry/sparse/factor");
BENCHMARK(sparse_stage<Stage::apply>)->Name("geometry/sparse/apply");
BENCHMARK(sparse_stage<Stage::solve>)->Name("geometry/sparse/solve");

namespace
{
	template <int Mode>
	void dec_stage(benchmark::State& state)
	{
		DecCase c;
		if (!c.valid())
		{
			state.SkipWithError("Wrong linear energy");
			return;
		}
		for (auto _ : state)
		{
			if constexpr (Mode == 0)
			{
				auto a = c.snapshot();
				benchmark::DoNotOptimize(a);
			}
			if constexpr (Mode == 1)
			{
				auto a = c.assemble();
				benchmark::DoNotOptimize(a);
			}
			if constexpr (Mode == 2)
			{
				auto a = c.stiffness.apply(c.x).value();
				benchmark::DoNotOptimize(a);
			}
		}
		state.counters["nnz"] = static_cast<double>(c.stiffness.nnz());
	}
} // namespace
BENCHMARK(dec_stage<0>)->Name("geometry/dec/topology");
BENCHMARK(dec_stage<1>)->Name("geometry/dec/assemble");
BENCHMARK(dec_stage<2>)->Name("geometry/dec/apply");

namespace
{
	void heat_reuse(benchmark::State& state)
	{
		HeatCase c;
		if (!c.valid())
		{
			state.SkipWithError("Wrong heat distance");
			return;
		}
		std::size_t i = 0;
		for (auto _ : state)
		{
			auto y = c.query(i);
			i = (i + 1) % c.mesh.x.size();
			benchmark::DoNotOptimize(y);
		}
		state.counters["factors"] = static_cast<double>(c.plan.factorizations());
	}
	void heat_spectrum(benchmark::State& state)
	{
		HeatCase c;
		auto r = c.spectrum();
		if (std::abs(r.values[0]) > 1e-9 || r.values[1] <= 0)
		{
			state.SkipWithError("Wrong modes");
			return;
		}
		for (auto _ : state)
		{
			auto y = c.spectrum();
			benchmark::DoNotOptimize(y);
		}
		state.counters["iterations"] = static_cast<double>(r.iterations);
		state.counters["solves"] = static_cast<double>(r.solves);
	}
} // namespace
BENCHMARK(heat_reuse)->Name("geometry/surface/new-source");
BENCHMARK(heat_spectrum)->Name("geometry/surface/spectrum4");

namespace
{
	template <bool Changed>
	void heat_cold(benchmark::State& state)
	{
		HeatCase c;
		if (!c.valid())
		{
			state.SkipWithError("Wrong distance after scale");
			return;
		}
		std::size_t i = 0;
		for (auto _ : state)
		{
			auto y = c.cold(Changed, i);
			i = (i + 1) % c.mesh.x.size();
			benchmark::DoNotOptimize(y);
		}
	}
} // namespace
BENCHMARK(heat_cold<false>)->Name("geometry/surface/first");
BENCHMARK(heat_cold<true>)->Name("geometry/surface/changed");
