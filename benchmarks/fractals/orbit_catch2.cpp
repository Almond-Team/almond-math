#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "almond/math/fractals.hpp"
#include "comparison.hpp"

TEST_CASE("Fixed quadratic orbit", "[fractal-control]")
{
	using namespace almond::math;
	REQUIRE(dynamics::iterate(0., -2., 4, fractals::Quadratic{}) == 2.);
	BENCHMARK("four quadratic steps", i)
	{
		return dynamics::iterate(0., double(i % 3) - 2., 4, fractals::Quadratic{});
	};
}

TEST_CASE("Julibrot paired edits", "[fractal-paired]")
{
	using namespace paired_orbit;
	for (unsigned i = 0; i < names.size(); ++i)
	{
		Fixture f(static_cast<Mode>(i));
		REQUIRE_NOTHROW(f.check());
		BENCHMARK(names[i])
		{
			return f.evaluate();
		};
		REQUIRE_NOTHROW(f.check());
	}
}
