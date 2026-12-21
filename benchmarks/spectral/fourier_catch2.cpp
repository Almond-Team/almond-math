#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fourier.hpp"

TEST_CASE("Fourier plan accounting", "[spectral-controls]")
{
	using namespace spectral_controls;
	const auto receipt = observe<Fourier>();
	REQUIRE(receipt.verified);
	REQUIRE(receipt.repeat.bytes == 0);
	REQUIRE(receipt.first.calls == Fourier::calls);
	REQUIRE(receipt.setup.peak == receipt.repeat.live);
	auto& resource = *std::pmr::get_default_resource();
	BENCHMARK("fourier prepare")
	{
		return Fourier::prepare(resource);
	};
	BENCHMARK_ADVANCED("fourier first")(Catch::Benchmark::Chronometer meter)
	{
		std::vector<Fourier::Table> fresh;
		fresh.reserve(static_cast<std::size_t>(meter.runs()));
		for (int i = 0; i < meter.runs(); ++i)
			fresh.push_back(Fourier::prepare(resource));
		meter.measure(
			[&](int i)
			{
				return Fourier::run(fresh.at(static_cast<std::size_t>(i)));
			});
	};
	auto plan = Fourier::prepare(resource);
	REQUIRE(Fourier::correct(Fourier::run(plan)));
	BENCHMARK("fourier repeat")
	{
		return Fourier::run(plan);
	};
	BENCHMARK("fourier total")
	{
		return Fourier::run(Fourier::prepare(resource));
	};
}
