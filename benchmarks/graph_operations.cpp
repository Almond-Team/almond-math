#include <array>
#include <functional>
#include <vector>

#include "graph_cases.hpp"

namespace
{
	namespace graph = almond::math::graph;
	namespace chain = almond::math::benchmarks::chain;
	enum class Method
	{
		direct,
		plan,
		small,
		cache,
		hit,
		read
	};

	void report(benchmark::State& state, graph::Statistics before, graph::Statistics after, std::size_t budget,
	            std::size_t operations)
	{
		const double count = static_cast<double>(state.iterations());
		state.counters["budget_bytes"] = static_cast<double>(budget);
		state.counters["executed"] = static_cast<double>(operations) / count;
		state.counters["hits"] = static_cast<double>(after.hits - before.hits) / count;
		state.counters["evicted"] = static_cast<double>(after.evictions - before.evictions) / count;
		state.counters["cached_bytes"] = static_cast<double>(after.peak_bytes);
	}

	template <Method Mode>
	void scalar(benchmark::State& state)
	{
		const auto length = static_cast<std::size_t>(state.range(0));
		const auto budget = Mode == Method::small                        ? (length == 1 ? 1 : sizeof(double)) :
		                    Mode == Method::cache || Mode == Method::hit ? length * sizeof(double) :
		                                                                   0;
		std::vector<chain::Scalar> ports(length + 1);
		graph::Execution run{chain::prepare(ports)};
		run.set_budget(budget);
		double x = 1.0;
		run.set(ports.front(), x).value();
		const auto expected = [&]
		{
			return x + 0.125 * static_cast<double>(length);
		};
		auto result = run.evaluate(ports.back()).value();
		if (result != expected() || run.statistics().evaluations != length)
		{
			state.SkipWithError("Wrong initial chain");
			return;
		}
		const auto before = run.statistics();
		for (auto _ : state)
		{
			if constexpr (Mode != Method::hit)
				x = -x;
			benchmark::DoNotOptimize(x);
			if constexpr (Mode == Method::direct)
			{
				result = x;
				for (std::size_t i = 0; i < length; ++i)
					result = chain::advance(result);
			}
			else
			{
				if constexpr (Mode != Method::hit)
					run.set(ports.front(), x).value();
				result = run.evaluate(ports.back()).value();
			}
			benchmark::DoNotOptimize(result);
		}
		const auto after = run.statistics();
		const auto count = static_cast<std::size_t>(state.iterations());
		const auto operations = Mode == Method::direct ? count * length : after.evaluations - before.evaluations;
		if (result != expected() || operations != (Mode == Method::hit ? 0 : count * length) ||
		    (Mode == Method::hit && after.hits - before.hits != count) ||
		    (Mode == Method::small && length > 1 && after.evictions == before.evictions))
			state.SkipWithError("Wrong scalar result or cache work");
		report(state, before, after, budget, operations);
	}

	struct Pair
	{
		double high, low;
	};

	template <Method Mode, bool Both>
	void branch(benchmark::State& state)
	{
		constexpr std::size_t budget = Mode == Method::small ? sizeof(double) : Mode == Method::cache ? 128 : 0;
		graph::Recorder recorder;
		auto x = recorder.input<double>("x");
		auto bias = recorder.input<int>("bias");
		auto square = recorder.apply<double>("square", std::multiplies<>{}, x, x);
		auto difference = recorder.apply<double>("difference", std::minus<>{}, square, x);
		auto shared = recorder.apply<Pair>(
			"pair",
			[](double a, double b)
			{
				return Pair{a, b};
			},
			square, difference);
		auto left = recorder.apply<double>(
			"left",
			[](const Pair& p, int b)
			{
				return p.high - b;
			},
			shared, bias);
		auto right = recorder.apply<double>(
			"right",
			[](const Pair& p)
			{
				return p.low * 0.25;
			},
			shared);
		graph::Execution run{recorder.finish().value()};
		run.set_budget(budget);
		const std::array ids{left.node, right.node};
		const auto query = std::span{ids}.first(Both ? 2 : 1);
		double value = 3.5;
		int offset = 1;
		using Answer = std::array<double, 2>;
		auto direct = [&]() -> Answer
		{
			const auto product = value * value;
			return {product - offset, Both ? (product - value) * 0.25 : 0.0};
		};
		auto evaluate = [&]() -> Answer
		{
			run.set(bias, offset).value();
			run.run(query).value();
			return {run.read(left).value(), Both ? run.read(right).value() : 0.0};
		};
		run.set(x, value).value();
		auto result = evaluate();
		constexpr std::size_t nodes = Both ? 5 : 4;
		if (result != direct() || run.statistics().evaluations != nodes || run.evaluations(shared.node) != 1 ||
		    run.evaluations(right.node) != static_cast<std::size_t>(Both))
		{
			state.SkipWithError("Wrong shared branch or selection");
			return;
		}
		const auto before = run.statistics();
		for (auto _ : state)
		{
			offset = -offset;
			if constexpr (Mode == Method::direct)
			{
				benchmark::DoNotOptimize(value);
				result = direct();
			}
			else
				result = evaluate();
			benchmark::DoNotOptimize(result);
		}
		const auto after = run.statistics();
		const auto count = static_cast<std::size_t>(state.iterations());
		const auto operations = Mode == Method::direct ? count * nodes : after.evaluations - before.evaluations;
		if (result != direct() || (Mode == Method::cache && operations != count) ||
		    (Mode == Method::plan && operations != count * nodes) ||
		    (Mode == Method::small && after.evictions == before.evictions))
			state.SkipWithError("Wrong partial update");
		state.counters["param_outputs"] = Both ? 2 : 1;
		report(state, before, after, budget, operations);
	}

	using Array = std::vector<double>;
	constexpr std::size_t elements = 4096;
	auto fill(double x) -> Array
	{
		Array values(elements);
		for (std::size_t i = 0; i < elements; ++i)
			values[i] = x + static_cast<double>(i);
		return values;
	}

	template <Method Mode>
	void array(benchmark::State& state)
	{
		constexpr std::size_t budget = Mode == Method::small                        ? 64 :
		                               Mode == Method::cache || Mode == Method::hit ? 131072 :
		                                                                              0;
		graph::Recorder recorder;
		auto source = recorder.input<double>("x");
		auto buffer = recorder.apply<Array>("buffer", fill, source);
		auto out = recorder.output("result", buffer);
		graph::Execution run{recorder.finish().value()};
		run.set_budget(budget);
		double x = 1.0;
		run.set(source, x).value();
		auto result = run.evaluate(out).value();
		if (result != fill(x))
		{
			state.SkipWithError("Wrong initial array");
			return;
		}
		const auto before = run.statistics();
		const auto produced = run.evaluations(buffer.node);
		for (auto _ : state)
		{
			if constexpr (Mode == Method::read)
				result = run.read(out).value();
			else if constexpr (Mode == Method::hit)
				result = run.evaluate(out).value();
			else
			{
				x = -x;
				if constexpr (Mode == Method::direct)
					result = fill(x);
				else
				{
					run.set(source, x).value();
					result = run.evaluate(out).value();
				}
			}
			benchmark::DoNotOptimize(result);
			benchmark::ClobberMemory();
		}
		const auto count = static_cast<std::size_t>(state.iterations());
		const auto operations = Mode == Method::direct ? count : run.evaluations(buffer.node) - produced;
		if (result != fill(x) || operations != (Mode == Method::read || Mode == Method::hit ? 0 : count))
			state.SkipWithError("Wrong owned array or producer count");
		state.counters["param_elements"] = static_cast<double>(elements);
		report(state, before, run.statistics(), budget, operations);
	}

	BENCHMARK(scalar<Method::direct>)->Name("graph/chain/direct")->Arg(1)->Arg(16)->Arg(256)->Arg(4096)->UseRealTime();
	BENCHMARK(scalar<Method::plan>)->Name("graph/chain/plan")->Arg(1)->Arg(16)->Arg(256)->Arg(4096)->UseRealTime();
	BENCHMARK(scalar<Method::small>)->Name("graph/chain/small")->Arg(1)->Arg(16)->Arg(256)->Arg(4096)->UseRealTime();
	BENCHMARK(scalar<Method::cache>)->Name("graph/chain/cache")->Arg(1)->Arg(16)->Arg(256)->Arg(4096)->UseRealTime();
	BENCHMARK(scalar<Method::hit>)->Name("graph/chain/hit")->Arg(1)->Arg(16)->Arg(256)->Arg(4096)->UseRealTime();
	BENCHMARK((branch<Method::direct, false>))->Name("graph/branch/one/direct")->UseRealTime();
	BENCHMARK((branch<Method::plan, false>))->Name("graph/branch/one/plan")->UseRealTime();
	BENCHMARK((branch<Method::direct, true>))->Name("graph/branch/both/direct")->UseRealTime();
	BENCHMARK((branch<Method::plan, true>))->Name("graph/branch/both/plan")->UseRealTime();
	BENCHMARK((branch<Method::small, true>))->Name("graph/branch/both/small")->UseRealTime();
	BENCHMARK((branch<Method::cache, true>))->Name("graph/branch/both/cache")->UseRealTime();
	BENCHMARK(array<Method::direct>)->Name("graph/array/direct")->UseRealTime();
	BENCHMARK(array<Method::plan>)->Name("graph/array/plan")->UseRealTime();
	BENCHMARK(array<Method::small>)->Name("graph/array/small")->UseRealTime();
	BENCHMARK(array<Method::cache>)->Name("graph/array/cache")->UseRealTime();
	BENCHMARK(array<Method::hit>)->Name("graph/array/hit")->UseRealTime();
	BENCHMARK(array<Method::read>)->Name("graph/array/read")->UseRealTime();
} // namespace
