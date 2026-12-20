#include <benchmark/benchmark.h>

#include "almond/math/ga/sparse.hpp"
namespace
{
	using namespace almond::math::ga;
	template <bool Sparse>
	void product(benchmark::State& state)
	{
		using B = SparseMV<Pga3<>, double, 3, 5, 6, 9, 10, 12>;
		B a{{4, 1, 3, -2, -2, 1}}, b{{0, 1, 0, 0, 0, 1}};
		auto x = to_dense(a), y = to_dense(b);
		const auto result = to_dense(geometric_product(a, b));
		const auto expected = geometric_product(x, y);
		for (std::size_t i = 0; i < 16; ++i)
			if (result[i] != expected[i])
			{
				state.SkipWithError("PGA pair mismatch");
				return;
			}
		auto run = [&](auto& l, auto& r)
		{
			for (auto _ : state)
			{
				benchmark::DoNotOptimize(l);
				benchmark::DoNotOptimize(r);
				auto value = geometric_product(l, r);
				benchmark::DoNotOptimize(value);
			}
		};
		if constexpr (Sparse)
			run(a, b);
		else
			run(x, y);
	}
} // namespace
BENCHMARK_TEMPLATE(product, true)->Name("algebra/pga/sparse");
BENCHMARK_TEMPLATE(product, false)->Name("algebra/pga/dense");
