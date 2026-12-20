#include <array>
#include <benchmark/benchmark.h>
#include <vector>

#include "almond/math/calculus.hpp"

namespace
{
	using namespace almond::math::calculus;
	constexpr std::size_t count = 257, directions = 7;
	struct Row
	{
		double x;
		std::array<double, directions> d;
	};
	struct Channels
	{
		std::array<std::vector<double>, directions + 1> values;
		Channels()
		{
			for (auto& channel : values)
				channel.resize(count);
		}
	};
	template <std::size_t N, bool SoA>
	void forward_layout(benchmark::State& state)
	{
		std::vector<Row> rows(count);
		Channels channels;
		for (std::size_t i = 0; i < count; ++i)
		{
			rows[i].x = channels.values[0][i] = static_cast<double>(i) / 256;
			for (std::size_t k = 0; k < directions; ++k)
				rows[i].d[k] = channels.values[k + 1][i] = static_cast<double>(k + 1);
		}
		std::vector<Row> output(count);
		Channels result;
		const auto compute = [&]
		{
			for (std::size_t base = 0; base < directions; base += N)
			{
				for (std::size_t i = 0; i < count; ++i)
				{
					Jet<double, N> x{SoA ? channels.values[0][i] : rows[i].x};
					for (std::size_t k = 0; k < N && base + k < directions; ++k)
						tangent(x, k) = SoA ? channels.values[base + k + 1][i] : rows[i].d[base + k];
					auto y = x * x + x;
					if constexpr (SoA)
						result.values[0][i] = y.real;
					else
						output[i].x = y.real;
					for (std::size_t k = 0; k < N && base + k < directions; ++k)
					{
						if constexpr (SoA)
							result.values[base + k + 1][i] = tangent(y, k);
						else
							output[i].d[base + k] = tangent(y, k);
					}
				}
			}
		};
		for (auto _ : state)
		{
			compute();
			benchmark::ClobberMemory();
		}
		for (std::size_t i = 0; i < count; ++i)
		{
			const auto x = rows[i].x;
			if ((SoA ? result.values[0][i] : output[i].x) != x * x + x)
				state.SkipWithError("Wrong value");
			for (std::size_t k = 0; k < directions; ++k)
				if ((SoA ? result.values[k + 1][i] : output[i].d[k]) != (2 * x + 1) * rows[i].d[k])
					state.SkipWithError("Wrong JVP");
		}
		state.counters["passes"] = static_cast<double>((directions + N - 1) / N);
	}
	BENCHMARK((forward_layout<1, true>))->Name("ad/layout/soa/1")->UseRealTime();
	BENCHMARK((forward_layout<1, false>))->Name("ad/layout/aos/1")->UseRealTime();
	BENCHMARK((forward_layout<2, true>))->Name("ad/layout/soa/2")->UseRealTime();
	BENCHMARK((forward_layout<2, false>))->Name("ad/layout/aos/2")->UseRealTime();
	BENCHMARK((forward_layout<4, true>))->Name("ad/layout/soa/4")->UseRealTime();
	BENCHMARK((forward_layout<4, false>))->Name("ad/layout/aos/4")->UseRealTime();
	BENCHMARK((forward_layout<8, true>))->Name("ad/layout/soa/8")->UseRealTime();
	BENCHMARK((forward_layout<8, false>))->Name("ad/layout/aos/8")->UseRealTime();
} // namespace
