#include <array>
#include <benchmark/benchmark.h>
#include <string>

#include "../examples/scene_graph.hpp"

namespace
{
	namespace scene = almond::math::examples::scene;
	namespace graph = almond::math::graph;
	constexpr std::size_t count = 256;
	enum class Update
	{
		unchanged,
		planes,
		first,
		both
	};
	enum class Method
	{
		direct,
		plan,
		small,
		cached
	};

	struct Coordinates
	{
		scene::Points points;
		std::array<float, count> x{}, zero{};
		Coordinates()
		{
			for (std::size_t i = 0; i < count; ++i)
			{
				x[i] = static_cast<float>(i % 17) - 8;
				points.emplace_back(almond::math::linalg::make_vec(x[i], 0.f, 0.f));
			}
		}
		auto view(bool soa) const -> scene::View
		{
			if (!soa)
				return scene::view(points);
			using Channel = almond::math::StridedSpan<const float>;
			auto zeros = Channel::make(std::span{zero}, count).value();
			return scene::View::from_soa({Channel::make(std::span{x}, count).value(), zeros, zeros}).value();
		}
		void set_first(float v)
		{
			x[0] = v;
			points.front() = scene::Points::value_type{almond::math::linalg::make_vec(v, 0.f, 0.f)};
		}
	};

	auto direct(scene::View source, const scene::Planes& planes, std::size_t offset) -> scene::List
	{
		const auto p = scene::transform(source, scene::translation()).value();
		const auto mask = scene::visibility(p, planes).value();
		return scene::select_visible(p, mask, offset).value();
	}

	void scene_change(benchmark::State& state, bool soa, Update update, Method mode)
	{
		std::array<Coordinates, 2> points;
		graph::Recorder recording;
		auto map = recording.constant("translation", scene::translation());
		auto planes = recording.input<scene::Planes>("planes");
		const std::array blocks{scene::block(recording, map, planes, 0), scene::block(recording, map, planes, count)};
		graph::Execution run(recording.finish().value());
		auto box = scene::box(4);
		std::array<scene::List, 2> actual;
		const std::array views{points[0].view(soa), points[1].view(soa)};
		const auto budget = mode == Method::cached ? 65536u : mode == Method::small ? 4096u : 0u;
		auto bind = [&](std::size_t i, std::uint64_t version)
		{
			run.set_borrowed(blocks[i].source, views[i], graph::Version{i, version}).value();
		};
		auto execute = [&]
		{
			if (mode == Method::direct)
			{
				for (std::size_t i = 0; i < 2; ++i)
					actual[i] = direct(views[i], box, i * count);
			}
			else
			{
				run.run(std::array{blocks.front().visible.node, blocks.back().visible.node}).value();
				for (std::size_t i = 0; i < 2; ++i)
					actual[i] = run.read(blocks[i].visible).value();
			}
		};
		if (mode != Method::direct)
		{
			run.set_budget(budget);
			run.set(planes, box).value();
			for (std::size_t i = 0; i < 2; ++i)
				bind(i, 0);
		}
		execute();
		const auto before = run.statistics();
		std::uint64_t version = 0;
		const std::size_t changed = update == Update::both ? 2 : update == Update::first ? 1 : 0;
		for (auto _ : state)
		{
			++version;
			if (update == Update::planes)
			{
				box = scene::box(version % 2 == 1 ? 3.f : 4.f);
				if (mode != Method::direct)
					run.set(planes, box).value();
			}
			for (std::size_t i = 0; i < changed; ++i)
			{
				points[i].set_first(version % 2 == 1 ? 1.f : -8.f);
				if (mode != Method::direct)
					bind(i, version);
			}
			execute();
			benchmark::DoNotOptimize(actual);
			benchmark::ClobberMemory();
		}
		const auto after = run.statistics();
		for (std::size_t i = 0; i < 2; ++i)
		{
			if (actual[i] != direct(points[i].view(false), box, i * count))
				state.SkipWithError("Wrong visible list");
			if (mode == Method::cached || mode == Method::plan)
			{
				auto expected = 1 + ((mode == Method::plan || i < changed) ? version : 0);
				if (run.evaluations(blocks[i].positions.node) != expected)
					state.SkipWithError("Unexpected transform count");
			}
		}
		if (mode == Method::small && after.evictions == before.evictions)
			state.SkipWithError("No LRU eviction");
		const auto work = after.evaluations - before.evaluations;
		if (mode == Method::cached && work != version * (update == Update::planes ? 4 : changed * 3))
			state.SkipWithError("Unexpected scene operations");
		auto n = static_cast<double>(version);
		state.counters["budget_bytes"] = budget;
		state.counters["cached_bytes"] = static_cast<double>(after.peak_bytes);
		state.counters["transforms"] = mode == Method::direct ?
		                                   2. :
		                                   static_cast<double>(run.evaluations(blocks[0].positions.node) +
		                                                       run.evaluations(blocks[1].positions.node) - 2) /
		                                       n;
		state.counters["hits"] = static_cast<double>(after.hits - before.hits) / n;
		state.counters["evicted"] = static_cast<double>(after.evictions - before.evictions) / n;
		state.counters["executed"] = mode == Method::direct ? 6. : static_cast<double>(work) / n;
	}
	const auto registered = []
	{
		for (bool soa : {false, true})
			for (auto update : {Update::unchanged, Update::planes, Update::first, Update::both})
				for (auto mode : {Method::direct, Method::plan, Method::small, Method::cached})
				{
					constexpr std::array updates{"same", "planes", "block", "both"};
					constexpr std::array modes{"direct", "plan", "small", "cache"};
					const std::string name = std::string{soa ? "scene/soa/" : "scene/aos/"} +
					                         updates.at(static_cast<unsigned>(update)) + "/" +
					                         modes.at(static_cast<unsigned>(mode));
					benchmark::RegisterBenchmark(name.c_str(), scene_change, soa, update, mode)->UseRealTime();
				}
		return true;
	}();
} // namespace
