#include <array>
#include <benchmark/benchmark.h>
#include <chrono>

#include "../../tests/fractals/graph_fixture.hpp"

namespace
{
	using namespace almond::math::tests::orbits;
	namespace graph = almond::math::graph;
	using Clock = std::chrono::steady_clock;
	enum class Stage
	{
		direct,
		record,
		finish,
		context,
		first,
		invalidate,
		warm,
		copy,
		ref,
		aba,
		extend
	};

	void orbit_graph(benchmark::State& state, Stage stage)
	{
		std::array<Sample<C>, 65> a{}, b{};
		for (std::size_t i = 0; i < a.size(); ++i)
		{
			a[i] = {i, C{i % 2 ? 0. : 1.}};
			b[i] = {i, C{3.}};
		}
		const auto view = [](const auto& data)
		{
			return Seeds<C>::make(std::span{data}, data.size()).value();
		};
		const auto input = view(a), other = view(b);
		graph::Recorder recording;
		const auto h = build(recording);
		auto plan = recording.finish().value();
		const auto port = h.ports.state;
		const std::array outputs{port.node};
		graph::Execution run(plan);
		const auto budget = static_cast<std::size_t>(state.range(0));
		run.set_budget(budget);
		if (!bind_tile(run, h, input, 8))
		{
			state.SkipWithError("invalid input");
			return;
		}
		run.run(outputs).value();
		const Request request{{1, 1}, a.size(), 8};
		auto direct = julia(C{-1.}, input, request, {}).value();
		const auto prefix = julia(C{-1.}, input, {{1, 1}, a.size(), 2}, {}).value();
		const auto reference = a.size() * 8;
		if (direct.transitions != reference || run.read_ref(port)->get().transitions != reference ||
		    julia(C{-1.}, other, request, {})->transitions != 0)
		{
			state.SkipWithError("unexpected step count");
			return;
		}
		std::size_t transitions = 0, evaluations = 0, hits = 0, evictions = 0, peak = 0, copies = 0;
		const auto check = [&](graph::Execution& context)
		{
			const auto& result = context.read_ref(port).value().get();
			if (result.transitions != reference || result.lanes.back().value.last != direct.lanes.back().value.last)
				state.SkipWithError("wrong tile");
		};
		auto timed = [&](auto&& fn)
		{
			const auto t = Clock::now();
			auto result = fn();
			benchmark::DoNotOptimize(result);
			benchmark::ClobberMemory();
			state.SetIterationTime(std::chrono::duration<double>(Clock::now() - t).count());
		};
		for (auto _ : state)
		{
			const auto before = run.statistics();
			const auto calls = run.evaluations(port.node);
			switch (stage)
			{
				case Stage::direct:
				case Stage::extend:
					{
						const Tile empty;
						const auto& from = stage == Stage::direct ? empty : prefix;
						const auto start = Clock::now();
						auto result = julia(C{-1.}, input, request, from).value();
						benchmark::DoNotOptimize(result);
						state.SetIterationTime(std::chrono::duration<double>(Clock::now() - start).count());
						copies += from.lanes.size();
						if (result.transitions + from.transitions != reference ||
						    result.lanes.back().value.last != direct.lanes.back().value.last)
							state.SkipWithError("wrong prefix");
						transitions += result.transitions;
						break;
					}
				case Stage::record:
					{
						graph::Recorder r;
						timed(
							[&]
							{
								return build(r);
							});
						break;
					}
				case Stage::finish:
					timed(
						[&]
						{
							return recording.finish().value();
						});
					break;
				case Stage::context:
					timed(
						[&]
						{
							return graph::Execution(plan);
						});
					break;
				case Stage::first:
					{
						graph::Execution fresh(plan);
						fresh.set_budget(budget);
						if (!bind_tile(fresh, h, input, 8))
						{
							state.SkipWithError("setup failed");
							return;
						}
						timed(
							[&]
							{
								return fresh.run(outputs);
							});
						check(fresh);
						transitions += fresh.read_ref(port)->get().transitions;
						evaluations += fresh.statistics().evaluations;
						peak = std::max(peak, fresh.statistics().peak_bytes);
						break;
					}
				case Stage::invalidate:
					timed(
						[&]
						{
							return run.set(h.parameter, C{-1.});
						});
					run.run(outputs).value();
					break;
				case Stage::warm:
					timed(
						[&]
						{
							return run.run(outputs);
						});
					check(run);
					transitions += (run.evaluations(port.node) - calls) * run.read_ref(port)->get().transitions;
					break;
				case Stage::copy:
					timed(
						[&]
						{
							return run.read(port);
						});
					copies += a.size();
					break;
				case Stage::ref:
					timed(
						[&]
						{
							return run.read_ref(port);
						});
					break;
				case Stage::aba:
					{
						run.clear_cache();
						StepIndex steps = 0;
						timed(
							[&]
							{
								// A was requested above. Measure the complete three-request sequence with a cold A.
								for (auto tile : {0, 1, 0})
								{
									run.set_borrowed(h.input, tile ? other : input,
									                 graph::Version{static_cast<std::uint64_t>(tile + 1), 1})
										.value();
									run.run(outputs).value();
									steps += run.read_ref(port)->get().transitions;
								}
								return steps;
							});
						if (steps != 2 * reference || run.evaluations(port.node) != calls + 3)
							state.SkipWithError("A,B,A did not recompute");
						transitions += steps;
						break;
					}
			}
			peak = std::max(peak, before.peak_bytes);
			if (stage != Stage::invalidate)
			{
				const auto after = run.statistics();
				evaluations += after.evaluations - before.evaluations;
				hits += after.hits - before.hits;
				evictions += after.evictions - before.evictions;
				peak = std::max(peak, after.peak_bytes);
			}
		}
		const auto n = static_cast<double>(state.iterations());
		state.counters["transitions"] = transitions / n;
		state.counters["evaluations"] = evaluations / n;
		state.counters["hits"] = hits / n;
		state.counters["evictions"] = evictions / n;
		state.counters["copied_lanes"] = copies / n;
		state.counters["peak_cached_bytes"] = static_cast<double>(peak);
	}
	BENCHMARK_CAPTURE(orbit_graph, direct, Stage::direct)->Arg(0)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, record, Stage::record)->Arg(0)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, finish, Stage::finish)->Arg(0)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, context, Stage::context)->Arg(0)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, first, Stage::first)->Arg(65536)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, invalidate, Stage::invalidate)->Arg(65536)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, warm, Stage::warm)->Arg(0)->Arg(1)->Arg(65536)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, copy, Stage::copy)->Arg(65536)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, ref, Stage::ref)->Arg(65536)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, aba, Stage::aba)->Arg(65536)->UseManualTime();
	BENCHMARK_CAPTURE(orbit_graph, extend, Stage::extend)->Arg(0)->UseManualTime();
} // namespace
