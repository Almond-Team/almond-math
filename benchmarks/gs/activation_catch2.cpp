#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "operations.hpp"

TEST_CASE("Gaussian splatting operations", "[gs]")
{
	using namespace gs_bench::operations;
	Fixture fixture;
	for (const auto scenario : scenarios)
	{
		const auto check = validate(fixture, scenario.path);
		CAPTURE(scenario.name, check.checksum, check.expected, check.max_absolute);
		REQUIRE(check.valid);
		BENCHMARK(scenario.name, i)
		{
			return fixture.run(scenario.path, static_cast<std::size_t>(i) % rows);
		};
	}
	// A mismatched input must invalidate the result before any performance comparison.
	fixture.input[2].raw.logit += .01;
	REQUIRE_FALSE(validate(fixture, Path::activation).valid);
}
