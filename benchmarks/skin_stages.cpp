#include <benchmark/benchmark.h>

#include "../examples/skin_batches.hpp"
namespace
{
	using namespace almond::math::examples::skin_batches;
	enum class Stage
	{
		prepare,
		convert,
		gather,
		apply,
		linear
	};
	template <Stage Step>
	void measure(benchmark::State& state)
	{
		auto n = static_cast<std::size_t>(state.range(0));
		Mesh mesh{n};
		float z = 0.5f;
		auto palette = prepare(z);
		auto transform = almond::math::batch::prepare(*almond::math::lie::from_rigid(palette[0].rigid()));
		auto source = channels<const float>(mesh.positions, n);
		auto dest = channels<float>(mesh.output, n);
		if (!mesh.apply(palette) || mesh.output[0] != 2.f)
		{
			state.SkipWithError("Wrong DQS output");
			return;
		}
		for (auto _ : state)
		{
			if constexpr (Step == Stage::prepare)
			{
				benchmark::DoNotOptimize(z);
				palette = prepare(z);
				benchmark::DoNotOptimize(palette);
			}
			if constexpr (Step == Stage::convert)
				mesh.convert();
			if constexpr (Step == Stage::gather)
			{
				float sum = 0;
				for (const auto& item : mesh.weights)
					for (auto index : item.indices)
						sum += palette.at(index).pair().real.real();
				benchmark::DoNotOptimize(sum);
			}
			if constexpr (Step == Stage::apply)
			{
				auto result = mesh.apply(palette);
				benchmark::DoNotOptimize(result);
			}
			if constexpr (Step == Stage::linear)
			{
				auto result = transform.apply(source, dest, mesh.status);
				benchmark::DoNotOptimize(result);
			}
			benchmark::ClobberMemory();
		}
	}
	BENCHMARK(measure<Stage::prepare>)->Name("algebra/skin/prepare")->Arg(1)->UseRealTime();
	BENCHMARK(measure<Stage::convert>)->Name("algebra/skin/convert")->Arg(1)->Arg(137)->Arg(4096)->UseRealTime();
	BENCHMARK(measure<Stage::gather>)->Name("algebra/skin/gather")->Arg(1)->Arg(137)->Arg(4096)->UseRealTime();
	BENCHMARK(measure<Stage::apply>)->Name("algebra/skin/apply")->Arg(1)->Arg(137)->Arg(4096)->UseRealTime();
	BENCHMARK(measure<Stage::linear>)->Name("algebra/skin/linear")->Arg(1)->Arg(137)->Arg(4096)->UseRealTime();
} // namespace
