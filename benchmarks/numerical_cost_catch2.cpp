#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "../tests/cases/numerical_cost.hpp"

TEST_CASE("Numerical counter control", "[numerical-cost]")
{
	using namespace almond::math::tests::numerical;
	REQUIRE(valid(observe()));
	auto input = samples;
	BENCHMARK_ADVANCED("Squared norm")(Catch::Benchmark::Chronometer meter)
	{
		meter.measure(
			[&](int i)
			{
				input.front() = (i & 1) ? 2. : -2.;
				return squared_norm(input);
			});
	};
}
