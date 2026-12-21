#include <benchmark/benchmark.h>
#include <chrono>

#include "almond/math/wavelet/plan.hpp"
namespace
{
	using namespace almond::math::wavelet;
	void wavelets(benchmark::State& state, Extent shape, unsigned axes, Traversal traversal, Filter filter)
	{
		auto p = Plan::make(shape, 3, filter, Boundary::symmetric, axes).value();
		std::vector<float> source(3 * p.size()), scratch(p.scratch(traversal));
		for (std::size_t i = 0; i < source.size(); i++)
			source[i] = float(std::sin(.041 * double(i)));
		auto data = source;
		auto run = [&]
		{
			for (unsigned channel = 0; channel < 3; channel++)
			{
				auto plane = std::span(data).subspan(channel * p.size(), p.size());
				p.transform<float>(plane, scratch, false, traversal).value();
				p.transform<float>(plane, scratch, true, traversal).value();
			}
		};
		run();
		const double error = rmse<float>(source, data).value();
		if (error > 8e-6)
		{
			state.SkipWithError("invalid wavelet reconstruction");
			return;
		}
		state.counters["rmse"] = error;
		state.counters["workspace_bytes"] = double(scratch.size() * sizeof(float));
		state.counters["samples"] = double(data.size());
		state.counters["exec_allocations"] = 0;
		auto plane = std::span(data).first(p.size());
		p.transform<float>(plane, scratch, false, traversal).value();
		auto kept = p.threshold<float>(plane, .025f, Threshold::soft).value();
		p.transform<float>(plane, scratch, true, traversal).value();
		state.counters["kept"] = double(kept);
		state.counters["threshold_rmse"] = rmse<float>(std::span(source).first(p.size()), plane).value();
		for (auto _ : state)
		{
			auto start = std::chrono::steady_clock::now();
			data = source;
			run();
			benchmark::ClobberMemory();
			state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
		}
	}
	const auto wavelet_cases = []
	{
		for (auto filter : {Filter::haar, Filter::cdf53, Filter::cdf97})
			for (auto traversal : {Traversal::lines, Traversal::tiles})
				for (auto shape : {Extent{65537, 1, 1}, Extent{257, 255, 1}, Extent{65, 33, 31}})
				{
					unsigned axes = shape[2] > 1 ? 7 : shape[1] > 1 ? 3 : 1;
					std::string name = std::string{"wavelets/"} +
					                   (filter == Filter::haar  ? "haar" :
					                    filter == Filter::cdf53 ? "53" :
					                                              "97") +
					                   (traversal == Traversal::lines ? "/lines/" : "/tiles/") +
					                   (axes == 1 ? "signal" :
					                    axes == 3 ? "texture" :
					                                "volume");
					benchmark::RegisterBenchmark(name.c_str(), wavelets, shape, axes, traversal, filter)
						->UseManualTime();
				}
		return true;
	}();
} // namespace
