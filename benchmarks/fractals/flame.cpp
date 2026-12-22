#include <benchmark/benchmark.h>

#include "almond/math/fractals/accumulation.hpp"
#include "almond/math/fractals/chain.hpp"

namespace
{
	using namespace almond::math;
	using namespace fractals;
	using namespace fractals::flame;
	using A = Accumulation<2, 3>;
	constexpr A::Knots knots{0, .5, 1};
	const statistics::AxisBins axis{{-2, 2}};
	const A::Colors rgb{linalg::make_vec(1., 0., 0.), linalg::make_vec(0., 1., 0.), linalg::make_vec(0., 0., 1.)};
	void measure(benchmark::State& state, int mode)
	{
		const auto select =
			MapSelection::make(
				MapWeights::make(std::array{1., 3., 5.}, std::array{0., 1., 1., 1., 0., 1., 1., 1., 0.}).value())
				.value();
		std::array<Map<float, 2>, 3> maps{};
		for (unsigned i = 0; i < 3; ++i)
		{
			maps[i].before.translation = geometry::Displacement<float, void, 2>{linalg::make_vec(.125f * i, -.125f)};
			maps[i].variations = {{Kind::linear, .5f}, {Kind::blur, .125f}};
			maps[i].color = .5f * i;
			maps[i].speed = 1;
			maps[i].opacity = i ? .5f : 1.f;
		}
		Map<float, 2> final;
		final.variations = {{Kind::blur}};
		final.speed = 0;
		auto generate = [&](unsigned rep)
		{
			auto a = A::make(rep, knots, {axis, axis}).value();
			Series<float, 2> series{select, maps, {19, rep}, 3, &final};
			for (unsigned i = 197; i < 197 + 4097; ++i)
			{
				Chain<float, 2> c{};
				c.id = i;
				auto b = a.block(i, 0, 32);
				series
					.advance(c, 32,
					         [&](auto, auto, auto, const auto& obs)
					         {
								 auto& x = obs.position.coordinates();
								 b.observe({x[0], x[1]}, obs.color, obs.opacity).value();
							 })
					.value();
				if (!a.deliver(b).value())
					throw std::logic_error("overlap");
			}
			return a;
		};
		auto a = generate(27);
		const auto result = a.color_sum(0, knots, rgb).value();
		state.counters["mass"] = result[0] + result[1] + result[2];
		state.counters["accepted"] = double(a.grid().cells()[0].count);
		state.counters["cell_bytes"] = sizeof(a.grid().cells()[0]);
		for (auto _ : state)
		{
			if (mode == 1)
			{
				benchmark::DoNotOptimize(a);
				auto r = a.color_sum(0, knots, rgb).value();
				benchmark::DoNotOptimize(r);
			}
			else
			{
				auto replay = generate(27);
				if (mode == 2)
				{
					auto r = replay.color_sum(0, knots, rgb).value();
					for (size_t k = 0; k < 3; ++k)
						if (r[k] != result[k])
							state.SkipWithError("replay");
					benchmark::DoNotOptimize(r);
				}
				benchmark::DoNotOptimize(replay);
			}
		}
	}
	BENCHMARK_CAPTURE(measure, weights, 0)->Name("flame/weights");
	BENCHMARK_CAPTURE(measure, palette, 1)->Name("flame/palette");
	BENCHMARK_CAPTURE(measure, replay, 2)->Name("flame/replay");
} // namespace
