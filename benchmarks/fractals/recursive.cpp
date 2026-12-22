#include <benchmark/benchmark.h>
#include <chrono>

#include "almond/math/fractals/instances.hpp"

namespace
{
	using namespace almond::math::fractals::recursive;
	using Cube = std::array<Surface::Key, 8>;
	auto expand(Cell<3> c) -> Cube
	{
		Cube v{};
		for (size_t i = 0; i < 8; ++i)
			for (size_t k = 0; k < 3; ++k)
				v[i][k] = c.origin[k] + ((i >> k) & 1);
		return v;
	}
	void measure(benchmark::State& state, int mode)
	{
		const auto level = 3;
		auto count = power(20, level).value();
		double first = 0;
		for (auto _ : state)
		{
			std::uint64_t check = 0;
			size_t emitted = 0;
			auto begin = std::chrono::steady_clock::now();
			auto send = [&](Path p, const Cube& v)
			{
				benchmark::DoNotOptimize(v);
				if (!emitted++)
					first += std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - begin).count();
				check += v[0][0] + p.id;
				return true;
			};
			if (mode == 0)
				cells<3>(Menger{}, level, {},
				         [&](Path p, Cell<3> c)
				         {
							 return send(p, expand(c));
						 })
					.value();
			else if (mode == 1)
			{
				auto tree = instances<3>(Menger{}, level, {}, SIZE_MAX).value();
				auto r = tree.expand(
					[&](auto v)
					{
						return send(v.path, expand(v.cell));
					});
				benchmark::DoNotOptimize(r);
			}
			else
			{
				std::vector<Cube> data;
				data.reserve(count);
				cells<3>(Menger{}, level, {},
				         [&](Path, Cell<3> c)
				         {
							 data.push_back(expand(c));
							 return true;
						 })
					.value();
				for (size_t j = 0; j < count; ++j)
					send({j, level}, data[j]);
			}
			if (emitted != count)
				state.SkipWithError("short output");
			benchmark::DoNotOptimize(check);
		}
		state.counters["payload"] = double(mode == 0 ? 0 : mode == 1 ? count * sizeof(Cell<3>) : count * sizeof(Cube));
		state.counters["first_ns"] = first / state.iterations();
	}
	BENCHMARK_CAPTURE(measure, stream, 0)->Name("recursive/stream");
	BENCHMARK_CAPTURE(measure, instances, 1)->Name("recursive/instances");
	BENCHMARK_CAPTURE(measure, explicit_cells, 2)->Name("recursive/explicit");
} // namespace
