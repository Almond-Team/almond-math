#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "sampling.hpp"

TEST_CASE("Sampling plan accounting", "[spectral-controls]")
{
	using namespace spectral_controls;
	const auto receipt = observe<Sampling>();
	REQUIRE(receipt.verified);
	REQUIRE(receipt.repeat.bytes == 0);
	REQUIRE(receipt.first.calls == Sampling::calls);
	REQUIRE(receipt.setup.peak == receipt.repeat.live);
	auto& resource = *std::pmr::get_default_resource();
	BENCHMARK("sampling prepare")
	{
		return Sampling::prepare(resource);
	};
	BENCHMARK_ADVANCED("sampling first")(Catch::Benchmark::Chronometer meter)
	{
		std::vector<Sampling::Table> fresh;
		fresh.reserve(static_cast<std::size_t>(meter.runs()));
		for (int i = 0; i < meter.runs(); ++i)
			fresh.push_back(Sampling::prepare(resource));
		meter.measure(
			[&](int i)
			{
				return Sampling::run(fresh.at(static_cast<std::size_t>(i)));
			});
	};
	auto plan = Sampling::prepare(resource);
	REQUIRE(Sampling::correct(Sampling::run(plan)));
	BENCHMARK("sampling repeat")
	{
		return Sampling::run(plan);
	};
	BENCHMARK("sampling total")
	{
		return Sampling::run(Sampling::prepare(resource));
	};
}
