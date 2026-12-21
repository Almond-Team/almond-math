#include <benchmark/benchmark.h>

#include "../tests/cases/approximation.hpp"

namespace
{
	using namespace almond::math::tests::approximation;
	template <Method M, bool Build>
	void approximation_cost(benchmark::State& state)
	{
		Error error{};
		if (!verify<M>(error))
		{
			state.SkipWithError("Value or derivative outside tolerance");
			return;
		}
		auto model = prepare<M>(.5);
		for (auto _ : state)
		{
			if constexpr (Build)
			{
				double radius = .5;
				benchmark::DoNotOptimize(radius);
				auto result = prepare<M>(radius);
				benchmark::DoNotOptimize(result);
			}
			else
				for (std::size_t i = 0; i < count; ++i)
				{
					const auto y = sample<M>(model, input(i));
					benchmark::DoNotOptimize(y);
				}
		}
		state.counters["max_abs"] = error.value;
		state.counters["slope_abs"] = error.slope;
		state.counters["probe_abs"] = error.step;
		state.SetItemsProcessed(state.iterations() * (Build ? 1 : static_cast<std::int64_t>(count)));
	}
	BENCHMARK_TEMPLATE(approximation_cost, Method::taylor, true);
	BENCHMARK_TEMPLATE(approximation_cost, Method::taylor, false);
	BENCHMARK_TEMPLATE(approximation_cost, Method::chebyshev, true);
	BENCHMARK_TEMPLATE(approximation_cost, Method::chebyshev, false);
	BENCHMARK_TEMPLATE(approximation_cost, Method::pade, true);
	BENCHMARK_TEMPLATE(approximation_cost, Method::pade, false);
} // namespace
