#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "matrix_action.hpp"

TEST_CASE("Matrix action baseline", "[algebra]")
{
	const almond::math::benchmarks::MatrixAction input;
	const auto sample = input.evaluate();
	REQUIRE(sample[0] == 50);
	REQUIRE(sample[1] == 122);
	BENCHMARK("algebra/matrix_action")
	{
		return input.evaluate();
	};
}
