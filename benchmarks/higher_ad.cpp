#include <benchmark/benchmark.h>

#include "almond/math/calculus/reverse/hessian.hpp"
namespace
{
	using namespace almond::math::calculus;
	constexpr auto polynomial = [](auto x, auto y)
	{
		auto s = x * y;
		return s * s + s;
	};
	void dense(benchmark::State& state)
	{
		auto p = at(2., -1.);
		if (hessian(polynomial, p).value() != std::vector<std::vector<double>>{{2, -7}, {-7, 8}})
		{
			state.SkipWithError("Wrong Hessian");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(p);
			auto h = hessian(polynomial, p).value();
			benchmark::DoNotOptimize(h);
		}
	}
	void action(benchmark::State& state)
	{
		auto p = at(2., -1.);
		auto v = along(3., 2.);
		if (reverse::hvp(polynomial, p, v)->components != std::vector<double>{-8, -5})
		{
			state.SkipWithError("Wrong Hv");
			return;
		}
		for (auto _ : state)
		{
			benchmark::DoNotOptimize(p);
			auto h = reverse::hvp(polynomial, p, v).value();
			benchmark::DoNotOptimize(h);
		}
	}
	BENCHMARK(dense)->Name("ad/higher/dense")->UseRealTime();
	BENCHMARK(action)->Name("ad/higher/hvp_cold")->UseRealTime();
} // namespace
