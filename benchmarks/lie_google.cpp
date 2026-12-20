#include <benchmark/benchmark.h>

#include "almond/math/lie/small_jacobian.hpp"
namespace
{
	using namespace almond::math::lie;
	template <int Path>
	void se3(benchmark::State& state)
	{
		using F = Motion<3>;
		using J = SmallJacobian<F, double>;
		Tangent<F, double> x, v;
		Cotangent<F, double> y;
		for (std::size_t i = 0; i < 6; ++i)
		{
			x[i] = 0.1 * static_cast<double>(i + 1);
			v[i] = static_cast<double>(i);
			y[i] = 1 - v[i];
		}
		auto j = *J::make(x, Side::left);
		state.counters["bytes"] = sizeof(j);
		for (auto _ : state)
		{
			if constexpr (Path == 0)
			{
				benchmark::DoNotOptimize(x);
				auto made = J::make(x, Side::left);
				benchmark::DoNotOptimize(made);
			}
			if constexpr (Path == 1)
			{
				benchmark::DoNotOptimize(v);
				auto value = j.apply(v);
				benchmark::DoNotOptimize(value);
			}
			if constexpr (Path == 2)
			{
				benchmark::DoNotOptimize(y);
				auto value = j.transpose(y);
				benchmark::DoNotOptimize(value);
			}
		}
	}
} // namespace
BENCHMARK_TEMPLATE(se3, 0)->Name("algebra/se3/prepare");
BENCHMARK_TEMPLATE(se3, 1)->Name("algebra/se3/jvp");
BENCHMARK_TEMPLATE(se3, 2)->Name("algebra/se3/vjp");
