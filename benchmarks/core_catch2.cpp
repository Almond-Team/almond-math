#include "almond/math/core/arithmetic.hpp"

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>

TEST_CASE("Benchmark coefficient addition", "[benchmark]")
{
	BENCHMARK_ADVANCED("add coefficients")(Catch::Benchmark::Chronometer meter)
	{
		meter.measure(
		    [](int iteration)
		    { return almond::math::add(static_cast<double>(iteration), 5.0); });
	};
}

int main(int argc, char **argv)
{
	return Catch::Session().run(argc, argv);
}
