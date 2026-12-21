#include <benchmark/benchmark.h>
#include <chrono>

#include "../../examples/spherical_field.hpp"
namespace
{
	using Field = almond::math::examples::SphericalField;
	using Method = Field::Method;
	void sphere_budget(benchmark::State& state, bool depth, Method method)
	{
		Field f(depth, method);
		f.reconstruct();
		auto& c = state.counters;
		c["reprojection"] = f.error(f.truth, f.grid);
		c["truncation"] = f.error(f.grid, f.restored);
		c["overall"] = f.error(f.truth, f.restored);
		c["payload"] = sizeof(f.packed);
		c["basis_bytes"] = double(f.basis.size() * sizeof(double));
		c["samples"] = double(f.grid.size());
		if (!(c["reprojection"] < .15 && c["overall"] < .6))
		{
			state.SkipWithError("invalid map error");
			return;
		}
		for (auto _ : state)
		{
			auto start = std::chrono::steady_clock::now();
			f.reconstruct();
			benchmark::ClobberMemory();
			state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		}
	}
	const auto sphere_cases = []
	{
		for (bool depth : {false, true})
			for (auto method : {Method::harmonics, Method::wavelets, Method::hybrid})
			{
				std::string name = std::string{"sphere/"} + (depth ? "depth/" : "light/") +
				                   (method == Method::harmonics ? "sh" :
				                    method == Method::wavelets  ? "details" :
				                                                  "hybrid");
				benchmark::RegisterBenchmark(name.c_str(), sphere_budget, depth, method)->UseManualTime();
			}
		return true;
	}();
} // namespace
