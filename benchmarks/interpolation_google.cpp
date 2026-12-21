#include <benchmark/benchmark.h>

#include "almond/math/interpolation/grid.hpp"

namespace
{
	using namespace almond::math;
	using namespace interpolation;
	enum class Stage
	{
		prepare,
		apply,
		both
	};
	template <Kernel K, Stage S>
	void interpolation_cost(benchmark::State& state)
	{
		constexpr std::array x{0., 1., 3., 5.};
		const Axis<double> axis{x, K};
		const std::array axes{axis, axis, axis};
		std::array<double, 64> data{};
		auto v = TensorView<double, 3>::make(std::span{data}, {4, 4, 4}, {1, 4, 16}).value();
		for (unsigned i = 0; i < 4; ++i)
			for (unsigned j = 0; j < 4; ++j)
				for (unsigned k = 0; k < 4; ++k)
					v.at({i, j, k}) = x[i] + 2 * x[j] - x[k];
		using G = GridWeights<double, 3>;
		std::array point{2., 1.75, 2.25};
		auto weights = G::prepare(axes, point).value();
		auto r = weights.apply(v);
		if (!r || std::abs(r->value - 3.25) + std::abs(r->gradient[0] - 1) + std::abs(r->gradient[1] - 2) +
		                  std::abs(r->gradient[2] + 1) >
		              1.e-12)
		{
			state.SkipWithError("Wrong interpolation");
			return;
		}
		for (auto _ : state)
		{
			if constexpr (S == Stage::apply)
			{
				benchmark::DoNotOptimize(data);
				auto result = weights.apply(v);
				benchmark::DoNotOptimize(result);
			}
			else
			{
				benchmark::DoNotOptimize(point);
				auto current = G::prepare(axes, point);
				if constexpr (S == Stage::prepare)
					benchmark::DoNotOptimize(current);
				else
				{
					auto result = current->apply(v);
					benchmark::DoNotOptimize(result);
				}
			}
		}
		state.counters["support"] = double(weights.support_size());
		state.counters["prepared_bytes"] = sizeof(G);
	}
	BENCHMARK_TEMPLATE(interpolation_cost, Kernel::linear, Stage::prepare);
	BENCHMARK_TEMPLATE(interpolation_cost, Kernel::linear, Stage::apply);
	BENCHMARK_TEMPLATE(interpolation_cost, Kernel::linear, Stage::both);
	BENCHMARK_TEMPLATE(interpolation_cost, Kernel::cubic, Stage::prepare);
	BENCHMARK_TEMPLATE(interpolation_cost, Kernel::cubic, Stage::apply);
	BENCHMARK_TEMPLATE(interpolation_cost, Kernel::cubic, Stage::both);
} // namespace
