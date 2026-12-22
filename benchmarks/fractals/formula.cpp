#include <benchmark/benchmark.h>

#include "../../examples/fractals/expression.hpp"
#include "almond/math/fractals/composition.hpp"

namespace
{
	using namespace demo::formula;
	using namespace almond::math::fractals;
	enum class Kind
	{
		fixed,
		prepared,
		parsed,
		prepare,
		parse
	};
	auto make()
	{
		return compose_steps<Complex, Complex>(
				   {Clause{CompositionMode::leaf}},
				   [](size_t, Complex z, Complex c, auto)
				   {
					   return z * z + c;
				   },
				   1)
		    .value();
	}
	void formula_cost(benchmark::State& state, Kind k)
	{
		const auto compiled = make();
		const auto program = Parser::compile("z*z+c").value();
		double p = -.125;
		benchmark::DoNotOptimize(p);
		const Arguments args{Complex{p}};
		auto evaluate = [&]
		{
			State v{};
			for (unsigned i = 0; i < 256; ++i)
			{
				if (k == Kind::fixed)
					v = {v.z * v.z + args.c, v.z};
				else if (k == Kind::prepared)
					v = {compiled.apply(v.z, args.c, i).value(), v.z};
				else
					v = program.step(v, args).value();
			}
			return v;
		};
		auto checked = evaluate();
		double z = 0., previous = 0.;
		for (unsigned i = 0; i < 256; ++i)
		{
			previous = z;
			z = z * z + p;
		}
		if (checked.z != Complex{z} || checked.previous != Complex{previous})
		{
			state.SkipWithError("invalid formula");
			return;
		}
		for (auto _ : state)
		{
			if (k == Kind::prepare)
			{
				auto x = make();
				benchmark::DoNotOptimize(x);
			}
			else if (k == Kind::parse)
			{
				auto x = Parser::compile("z*z+c");
				benchmark::DoNotOptimize(x);
			}
			else
			{
				auto x = evaluate();
				benchmark::DoNotOptimize(x);
			}
			benchmark::ClobberMemory();
		}
		state.counters["transitions"] = k == Kind::prepare || k == Kind::parse ? 0. : 256.;
	}
	BENCHMARK_CAPTURE(formula_cost, fixed, Kind::fixed)->UseRealTime();
	BENCHMARK_CAPTURE(formula_cost, prepared, Kind::prepared)->UseRealTime();
	BENCHMARK_CAPTURE(formula_cost, parsed, Kind::parsed)->UseRealTime();
	BENCHMARK_CAPTURE(formula_cost, prepare, Kind::prepare)->UseRealTime();
	BENCHMARK_CAPTURE(formula_cost, parse, Kind::parse)->UseRealTime();
} // namespace
