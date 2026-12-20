#include <benchmark/benchmark.h>
#include <cmath>

#include "almond/math/linalg/least_squares.hpp"

namespace
{
	using namespace almond::math::linalg;

	template <bool Reuse>
	void solve(benchmark::State& state)
	{
		Mat<3, 2, double> matrix;
		matrix(0, 0) = matrix(1, 1) = matrix(2, 0) = matrix(2, 1) = 1;
		Mat<3, 2, double> rhs;
		rhs(0, 0) = 1;
		rhs(1, 0) = 2;
		rhs(2, 0) = 4;
		rhs(0, 1) = 2;
		rhs(1, 1) = -3;
		rhs(2, 1) = -1;
		auto prepared = qr(matrix).value();
		const auto sample = least_squares(prepared, rhs).value();
		if (std::abs(sample(0, 0) - 4. / 3) > 1e-12 || std::abs(sample(1, 0) - 7. / 3) > 1e-12 ||
		    std::abs(sample(0, 1) - 2) > 1e-12 || std::abs(sample(1, 1) + 3) > 1e-12)
		{
			state.SkipWithError("Wrong least-squares solution");
			return;
		}
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(rhs);
			if constexpr (Reuse)
			{
				benchmark::DoNotOptimize(prepared);
				auto result = least_squares(prepared, rhs);
				benchmark::DoNotOptimize(result);
			}
			else
			{
				benchmark::DoNotOptimize(matrix);
				auto result = least_squares(qr(matrix).value(), rhs);
				benchmark::DoNotOptimize(result);
			}
		}
		state.counters["stored_factors_bytes"] = Reuse ? sizeof(prepared) : 0;
		state.counters["factorizations_per_solve"] = Reuse ? 0 : 1;
	}
} // namespace
BENCHMARK_TEMPLATE(solve, true)->Name("algebra/least_squares/reuse");
BENCHMARK_TEMPLATE(solve, false)->Name("algebra/least_squares/refactor");
