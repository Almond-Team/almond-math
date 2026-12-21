#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "discrete_cases.hpp"
#include "metric_cases.hpp"
TEST_CASE("Geometry benchmark inputs", "[geometry]")
{
	using namespace almond::math::tests::cases;
	REQUIRE(plane(32).faces.size() == 2048);
	BENCHMARK("geometry/inputs/plane32")
	{
		return plane(32);
	};
}
TEST_CASE("Geometry benchmark distance", "[geometry]")
{
	using namespace almond::math::benchmarks;
	HeatCase c;
	REQUIRE(c.valid());
	std::size_t i = 0;
	BENCHMARK("geometry/surface/first")
	{
		return c.cold(false, i++ % c.mesh.x.size());
	};
	BENCHMARK("geometry/surface/new-source")
	{
		return c.query(i++ % c.mesh.x.size());
	};
	BENCHMARK("geometry/surface/changed")
	{
		return c.cold(true, i++ % c.mesh.x.size());
	};
}
TEST_CASE("Geometry benchmark metric", "[geometry]")
{
	using namespace almond::math::benchmarks;
	MetricCase a(false), b(true);
	REQUIRE(a.valid(a.run()));
	REQUIRE(b.valid(b.run()));
	BENCHMARK("geometry/metric/prepare")
	{
		return a.prepare();
	};
	BENCHMARK("geometry/metric/energy")
	{
		return a.energy();
	};
	BENCHMARK("geometry/metric/solve")
	{
		return a.run();
	};
	BENCHMARK("geometry/metric/feedback")
	{
		return b.run();
	};
}
