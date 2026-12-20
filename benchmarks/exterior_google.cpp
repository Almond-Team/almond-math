#include <benchmark/benchmark.h>

#include "almond/math/exterior/map.hpp"
#include "almond/math/linalg/vector.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::linalg;
	using Matrix = Mat3<double>;

	auto direct(const Matrix& a) -> Matrix
	{
		Matrix result;
		for (std::size_t j = 0; j < 3; ++j)
			set_column(result, j, cross(column(a, (j + 1) % 3), column(a, (j + 2) % 3)));
		return result;
	}
	auto induced_cofactor(const Matrix& a) -> Matrix
	{
		// (e12,e13,e23) -> (e3,-e2,e1).
		const auto value = exterior::induced<2>(a);
		Matrix result;
		for (std::size_t i = 0; i < 3; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				result(i, j) = ((i + j) % 2 == 0 ? 1. : -1.) * value(2 - i, 2 - j);
		return result;
	}
	template <bool Direct>
	void cofactor(benchmark::State& state)
	{
		auto a = identity<VectorSpace<3>, double>();
		a(0, 0) = 2;
		a(1, 1) = 3;
		a(2, 2) = 0;
		a(0, 1) = 1;
		a(2, 1) = -2;
		a(1, 2) = 1;
		if (frobenius_norm(direct(a) - induced_cofactor(a)) != 0)
		{
			state.SkipWithError("Wrong orientation in exterior square");
			return;
		}
		for (auto iteration : state)
		{
			benchmark::DoNotOptimize(a);
			auto result = Direct ? direct(a) : induced_cofactor(a);
			benchmark::DoNotOptimize(result);
		}
	}
} // namespace
BENCHMARK_TEMPLATE(cofactor, true)->Name("algebra/cofactor/direct");
BENCHMARK_TEMPLATE(cofactor, false)->Name("algebra/cofactor/exterior");
