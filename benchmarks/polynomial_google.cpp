#include <array>
#include <benchmark/benchmark.h>
#include <bit>

#include "almond/math/polynomial.hpp"

namespace
{
	using namespace almond::math::polynomial;
	template <bool Paired, Fusion Mode>
	void polynomial_cost(benchmark::State& state)
	{
		const auto degree = static_cast<std::size_t>(state.range(0));
		DynamicPolynomial<double> p;
		for (std::size_t i = 0; i <= degree; ++i)
			p.coefficients.push_back(i % 2 ? -1. : 1.);
		std::array<double, 193> points{};
		std::vector<double> scratch(Paired ? (degree / 2 + 1) : 0);
		const auto evaluate = [&](double x)
		{
			if constexpr (Paired)
				return *estrin<Mode>(p, x, scratch);
			else
				return horner<Mode>(p, x);
		};
		double maximum = 0;
		for (unsigned i = 0; i < points.size(); ++i)
		{
			const auto x = (double(i) - 96.) / 128.;
			points[i] = x;
			const auto exact = (1. - std::pow(-x, static_cast<int>(degree + 1))) / (1. + x);
			const auto error = std::abs(evaluate(x) - exact);
			if (!(error <= 1.e-13))
			{
				state.SkipWithError("Geometric sum outside tolerance");
				return;
			}
			maximum = std::max(maximum, error);
		}
		for (auto _ : state)
			for (auto x : points)
			{
				const double value = evaluate(x);
				benchmark::DoNotOptimize(value);
			}
		state.counters["max_abs"] = maximum;
		state.counters["scratch_bytes"] = double(scratch.size() * sizeof(double));
		state.counters["squares"] = Paired ? double(std::bit_width(degree) - 1) : 0.;
		state.counters["multiply_add_pairs"] = double(degree);
		state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(points.size()));
	}
	BENCHMARK_TEMPLATE(polynomial_cost, false, Fusion::ordinary)->Arg(3)->Arg(7)->Arg(15)->Arg(31)->Arg(63);
	BENCHMARK_TEMPLATE(polynomial_cost, true, Fusion::ordinary)->Arg(3)->Arg(7)->Arg(15)->Arg(31)->Arg(63);
	BENCHMARK_TEMPLATE(polynomial_cost, false, Fusion::fused)->Arg(3)->Arg(7)->Arg(15)->Arg(31)->Arg(63);
	BENCHMARK_TEMPLATE(polynomial_cost, true, Fusion::fused)->Arg(3)->Arg(7)->Arg(15)->Arg(31)->Arg(63);
} // namespace
