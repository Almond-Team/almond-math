#include <array>
#include <chrono>

#include "graph_cases.hpp"

namespace
{
	namespace graph = almond::math::graph;
	namespace chain = almond::math::benchmarks::chain;
	using Clock = std::chrono::steady_clock;
	enum class Stage
	{
		nodes,
		edges,
		finalize,
		context,
		bind,
		first,
		warm,
		update,
		read
	};

	// Stop the manual clock before the stage result is destroyed.
	template <typename T>
	void finish(benchmark::State& state, Clock::time_point start, T& result)
	{
		benchmark::DoNotOptimize(result);
		benchmark::ClobberMemory();
		state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
	}

	template <Stage Phase>
	void lifecycle(benchmark::State& state)
	{
		constexpr std::size_t length = 256;
		constexpr std::size_t budget = Phase == Stage::update ? length * sizeof(double) : 0;
		std::array<chain::Scalar, length + 1> ports{};
		graph::NodeBuilder nodes;
		graph::RelationBuilder edges;
		chain::declare(nodes, ports);
		chain::wire(edges, ports);
		auto plan = graph::finalize(nodes, edges).value();
		const std::array outputs{ports.back().node};
		graph::Execution run{plan};
		run.set_budget(budget);
		double x = 1.0;
		const auto expected = [&]
		{
			return x + length * 0.125;
		};
		run.set(ports.front(), x).value();
		if (run.evaluate(ports.back()) != expected() || run.statistics().evaluations != length)
		{
			state.SkipWithError("Wrong lifecycle reference");
			return;
		}
		const auto before = run.statistics();
		double snapshot{};
		for (auto _ : state)
		{
			if constexpr (Phase == Stage::nodes)
			{
				std::array<chain::Scalar, length + 1> handles{};
				const auto start = Clock::now();
				graph::NodeBuilder fresh;
				chain::declare(fresh, handles);
				finish(state, start, fresh);
			}
			else if constexpr (Phase == Stage::edges)
			{
				const auto start = Clock::now();
				graph::RelationBuilder fresh;
				chain::wire(fresh, ports);
				finish(state, start, fresh);
			}
			else if constexpr (Phase == Stage::finalize)
			{
				const auto start = Clock::now();
				auto fresh = graph::finalize(nodes, edges).value();
				finish(state, start, fresh);
			}
			else if constexpr (Phase == Stage::context)
			{
				const auto start = Clock::now();
				graph::Execution fresh{plan};
				finish(state, start, fresh);
			}
			else if constexpr (Phase == Stage::first)
			{
				graph::Execution fresh{plan};
				fresh.set(ports.front(), x).value();
				const auto start = Clock::now();
				fresh.run(outputs).value();
				finish(state, start, fresh);
				if (fresh.read(ports.back()) != expected() || fresh.statistics().evaluations != length)
				{
					state.SkipWithError("Wrong first run");
					return;
				}
			}
			else if constexpr (Phase == Stage::update)
			{
				// Repopulate the full cache before timing the next invalidation.
				x = -x;
				const auto start = Clock::now();
				run.set(ports.front(), x).value();
				finish(state, start, run);
				run.run(outputs).value();
			}
			else if constexpr (Phase == Stage::bind)
			{
				x = -x;
				run.set(ports.front(), x).value();
			}
			else if constexpr (Phase == Stage::warm)
				run.run(outputs).value();
			else
			{
				snapshot = run.read(ports.back()).value();
				benchmark::DoNotOptimize(snapshot);
			}
		}
		const auto after = run.statistics();
		const auto calls = after.evaluations - before.evaluations;
		const auto count = static_cast<std::size_t>(state.iterations());
		if constexpr (Phase == Stage::bind)
			run.run(outputs).value();
		if (run.read(ports.back()) != expected() || (Phase == Stage::read && snapshot != expected()) ||
		    calls != ((Phase == Stage::warm || Phase == Stage::update) ? count * length : 0))
			state.SkipWithError("Wrong lifecycle result or recomputation count");
		state.counters["param_length"] = static_cast<double>(length);
		state.counters["budget_bytes"] = static_cast<double>(budget);
		state.counters["cached_bytes"] = static_cast<double>(after.peak_bytes);
		state.counters["executed"] = Phase == Stage::warm || Phase == Stage::first ? static_cast<double>(length) : 0.;
	}

	BENCHMARK(lifecycle<Stage::nodes>)->Name("graph/lifecycle/nodes")->UseManualTime();
	BENCHMARK(lifecycle<Stage::edges>)->Name("graph/lifecycle/edges")->UseManualTime();
	BENCHMARK(lifecycle<Stage::finalize>)->Name("graph/lifecycle/finalize")->UseManualTime();
	BENCHMARK(lifecycle<Stage::context>)->Name("graph/lifecycle/context")->UseManualTime();
	BENCHMARK(lifecycle<Stage::bind>)->Name("graph/lifecycle/bind")->UseRealTime();
	BENCHMARK(lifecycle<Stage::first>)->Name("graph/lifecycle/first")->UseManualTime();
	BENCHMARK(lifecycle<Stage::warm>)->Name("graph/lifecycle/warm")->UseRealTime();
	BENCHMARK(lifecycle<Stage::update>)->Name("graph/lifecycle/update")->UseManualTime();
	BENCHMARK(lifecycle<Stage::read>)->Name("graph/lifecycle/read")->UseRealTime();
} // namespace
