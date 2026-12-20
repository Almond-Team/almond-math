#include <benchmark/benchmark.h>

#include "../examples/scene_graph.hpp"

namespace
{
	namespace scene = almond::math::examples::scene;
	namespace graph = almond::math::graph;
	enum class Method
	{
		direct,
		plan,
		cached
	};
	auto direct(scene::View source, const scene::Planes& planes, std::size_t offset) -> scene::List
	{
		const auto p = scene::transform(source, scene::translation()).value();
		const auto mask = scene::visibility(p, planes).value();
		return scene::select_visible(p, mask, offset).value();
	}

	template <Method Mode, bool PlanesChanged>
	void scene_change(benchmark::State& state)
	{
		constexpr std::size_t count = 256;
		std::array<scene::Points, 2> points;
		for (auto& values : points)
			for (std::size_t i = 0; i < count; ++i)
				values.emplace_back(almond::math::linalg::make_vec(static_cast<float>(i % 17) - 8, 0.f, 0.f));
		graph::Recorder recording;
		auto map = recording.constant("translation", scene::translation());
		auto planes = recording.input<scene::Planes>("planes");
		const std::array blocks{scene::block(recording, map, planes, 0), scene::block(recording, map, planes, count)};
		graph::Execution run(recording.finish().value());
		auto box = scene::box(4);
		std::array<scene::List, 2> actual;
		auto execute = [&]
		{
			if constexpr (Mode == Method::direct)
			{
				for (std::size_t i = 0; i < 2; ++i)
					actual[i] = direct(scene::view(points[i]), box, i * count);
			}
			else
			{
				run.run(std::array{blocks.front().visible.node, blocks.back().visible.node}).value();
				for (std::size_t i = 0; i < 2; ++i)
					actual[i] = run.read(blocks[i].visible).value();
			}
		};
		if constexpr (Mode != Method::direct)
		{
			if constexpr (Mode == Method::cached)
				run.set_budget(65536);
			run.set(planes, box).value();
			for (std::size_t i = 0; i < 2; ++i)
				run.set_borrowed(blocks[i].source, scene::view(points[i]), graph::Version{i, 0}).value();
		}
		execute();
		std::uint64_t version = 0;
		for (auto _ : state)
		{
			++version;
			if constexpr (PlanesChanged)
			{
				box = scene::box(version % 2 == 1 ? 3.f : 4.f);
				if constexpr (Mode != Method::direct)
					run.set(planes, box).value();
			}
			else
			{
				points.front().front() =
					scene::Points::value_type{almond::math::linalg::make_vec(version % 2 == 1 ? 1.f : -8.f, 0.f, 0.f)};
				if constexpr (Mode != Method::direct)
					run.set_borrowed(blocks.front().source, scene::view(points.front()), graph::Version{0, version})
						.value();
			}
			execute();
			benchmark::DoNotOptimize(actual);
			benchmark::ClobberMemory();
		}
		for (std::size_t i = 0; i < 2; ++i)
		{
			if (actual[i] != direct(scene::view(points[i]), box, i * count))
				state.SkipWithError("Wrong visible list");
			if constexpr (Mode == Method::cached)
			{
				const auto expected = (i == 0 && !PlanesChanged) ? version + 1 : 1;
				if (run.evaluations(blocks[i].positions.node) != expected)
					state.SkipWithError("Unexpected transform count");
			}
		}
		state.counters["cached_bytes"] = static_cast<double>(run.statistics().peak_bytes);
		if constexpr (Mode != Method::direct)
		{
			state.counters["transforms"] = static_cast<double>(run.evaluations(blocks[0].positions.node) +
			                                                   run.evaluations(blocks[1].positions.node) - 2) /
			                               static_cast<double>(version);
			state.counters["hits"] = static_cast<double>(run.statistics().hits) / static_cast<double>(version);
		}
	}
	BENCHMARK((scene_change<Method::direct, true>))->Name("scene/planes/direct")->UseRealTime();
	BENCHMARK((scene_change<Method::plan, true>))->Name("scene/planes/plan")->UseRealTime();
	BENCHMARK((scene_change<Method::cached, true>))->Name("scene/planes/cache")->UseRealTime();
	BENCHMARK((scene_change<Method::direct, false>))->Name("scene/block/direct")->UseRealTime();
	BENCHMARK((scene_change<Method::plan, false>))->Name("scene/block/plan")->UseRealTime();
	BENCHMARK((scene_change<Method::cached, false>))->Name("scene/block/cache")->UseRealTime();
} // namespace
