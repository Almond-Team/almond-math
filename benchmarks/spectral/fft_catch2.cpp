#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "fft_phases.hpp"
TEST_CASE("CPU Fourier transform matrix", "[fft-phases]")
{
	using namespace fft_controls;
	for (std::size_t j = 0; j < names.size(); j++)
	{
		const std::string label{names[j]};
		Fixture f{static_cast<Kind>(j), 127};
		auto p = f.prepare(*std::pmr::get_default_resource());
		REQUIRE(f.check(p) < 1.e-9);
		BENCHMARK(label + " direct")
		{
			f.direct();
			return j < 2 || j >= 10 ? f.z[0].real : f.y[0];
		};
		BENCHMARK(label + " repeat")
		{
			f.run(p);
			return j < 2 || j >= 10 ? f.z[0].real : f.y[0];
		};
		BENCHMARK(label + " total")
		{
			auto fresh = f.prepare(*std::pmr::get_default_resource());
			f.run(fresh);
			return j < 2 || j >= 10 ? f.z[0].real : f.y[0];
		};
	}
}
