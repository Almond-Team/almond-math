// Standalone CSV probe. Build against each graph implementation separately.
#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "almond/math/graph.hpp"
#include "graph_allocation_probe.hpp"

namespace probe
{
	namespace graph = almond::math::graph;

	void require(bool ok, const char* message)
	{
		if (!ok)
			throw std::runtime_error(message);
	}

	// Count whole-array copies and moves, including those introduced by the executor.
	struct alignas(64) Samples
	{
		static constexpr std::size_t count = 4096;
		std::vector<double> data;
		explicit Samples(double x) : data(count, x) {}
		Samples(const Samples& other) : data(other.data)
		{
			++stage.copies;
		}
		Samples(Samples&& other) noexcept : data(std::move(other.data))
		{
			++stage.moves;
		}
		auto operator=(const Samples& other) -> Samples&
		{
			data = other.data;
			++stage.copies;
			return *this;
		}
		auto operator=(Samples&& other) noexcept -> Samples&
		{
			data = std::move(other.data);
			++stage.moves;
			return *this;
		}
		bool matches(double expected) const
		{
			return data.size() == count && std::ranges::all_of(data,
			                                                   [expected](double x)
			                                                   {
																   return x == expected;
															   });
		}
	};
} // namespace probe

template <>
struct almond::math::graph::CacheBytes<probe::Samples>
{
	static auto measure(const probe::Samples& value) noexcept -> std::size_t
	{
		return sizeof(value) + value.data.capacity() * sizeof(double);
	}
};

namespace probe
{
	template <typename Run>
	concept HasReferenceRead = requires(const Run& run, graph::Port<Samples> port) { run.read_ref(port); };

	void self_test()
	{
		const Scope scope{Origin::context};
		constexpr auto alignment = std::align_val_t{alignof(Samples)};
		auto* a = ::operator new(19);
		auto* b = ::operator new[](128, alignment);
		require(reinterpret_cast<std::uintptr_t>(b) % 64 == 0, "aligned allocation");
		::operator delete(a);
		{
			const Scope operation{Origin::operation};
			auto* c = ::operator new(7);
			::operator delete(c);
		}
		require(stage.allocations == 3 && stage.aligned == 1 && stage.requested == 154 && stage.peak == 147 &&
		            stage.user_allocations == 1 && stage.user_bytes == 7 && live == 128 &&
		            bytes(Origin::context) == 128,
		        "allocator counts");
		::operator delete[](b, alignment);
		require(live == 0 && stage.frees == 3, "allocator release");
	}

	struct Case
	{
		const char* name;
		std::size_t size, budget;
		std::optional<graph::Plan> plan;
		std::optional<graph::Execution> run;

		template <typename F>
		void measure(const char* label, Origin region, F action)
		{
			auto stats = [&]
			{
				return run ? run->statistics() : graph::Statistics{};
			};
			const auto before = stats();
			stage = {};
			stage.peak = live;
			{
				const Scope scope{region};
				action();
			}
			const auto after = run ? stats() : before;
			require(!run || after.bytes <= budget, "cache budget");
			std::printf("%s,%zu,%zu,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,", name, size, budget, label, stage.allocations,
			            stage.aligned, stage.requested, stage.frees, stage.peak, live, stage.user_allocations,
			            stage.user_bytes);
			std::printf("%zu,%zu,%zu,%zu,%zu,", bytes(Origin::builder), bytes(Origin::plan), bytes(Origin::context),
			            bytes(Origin::operation), bytes(Origin::reader));
			if (std::string_view{name} == "array")
				std::printf("%zu,%zu,", stage.copies, stage.moves);
			else
				std::printf(",,");
			std::printf("%zu,%zu,%zu,%zu,%zu\n", stage.operations, after.evaluations - before.evaluations,
			            after.hits - before.hits, after.evictions - before.evictions, run ? after.bytes : 0);
		}

		void prepare()
		{
			measure("context", Origin::context,
			        [&]
			        {
						run.emplace(*plan);
						run->set_budget(budget);
					});
		}

		void finish()
		{
			measure("clear", Origin::context,
			        [&]
			        {
						run->clear_cache();
					});
			measure("release_context", Origin::context,
			        [&]
			        {
						run.reset();
					});
			measure("release_plan", Origin::plan,
			        [&]
			        {
						plan.reset();
					});
			require(live == 0, "live data after plan destruction");
		}
	};

	void chain(std::size_t n, std::size_t budget)
	{
		Case test{"chain", n, budget};
		std::array<graph::Port<double>, 4097> ports{};
		std::optional<graph::NodeBuilder> nodes;
		std::optional<graph::RelationBuilder> edges;
		test.measure("nodes", Origin::builder,
		             [&]
		             {
						 nodes.emplace();
						 ports[0] = nodes->input<double>("x");
						 for (std::size_t i = 1; i <= n; ++i)
							 ports[i] = nodes->operation<double, double>("add",
							                                             [](double x)
							                                             {
																			 ++stage.operations;
																			 return x + 1.;
																		 });
					 });
		test.measure("edges", Origin::builder,
		             [&]
		             {
						 edges.emplace();
						 for (std::size_t i = 1; i <= n; ++i)
							 edges->connect(ports[i - 1], ports[i]);
					 });
		test.measure("finalize", Origin::plan,
		             [&]
		             {
						 test.plan.emplace(graph::finalize(*nodes, *edges).value());
					 });
		test.measure("release_builders", Origin::builder,
		             [&]
		             {
						 edges.reset();
						 nodes.reset();
					 });
		test.prepare();
		auto& run = *test.run;
		const std::array outputs{ports[n].node};
		auto execute = [&](const char* label, double input, std::size_t operations)
		{
			auto before = run.statistics();
			test.measure(label, Origin::context,
			             [&]
			             {
							 run.run(outputs).value();
						 });
			auto after = run.statistics();
			require(stage.operations == operations && after.evaluations - before.evaluations == operations,
			        "chain recomputation");
			require(after.hits - before.hits == (operations ? 0u : 1u), "chain hits");
			require(run.read(ports[n]).value() == input + static_cast<double>(n), "chain value");
		};
		test.measure("bind", Origin::context,
		             [&]
		             {
						 run.set(ports[0], 1.).value();
					 });
		execute("first", 1., n);
		if (budget && budget < n * sizeof(double))
			require(run.statistics().evictions != 0, "missing chain eviction");
		execute("unchanged", 1., budget ? 0 : n);
		test.measure("update", Origin::context,
		             [&]
		             {
						 run.set(ports[0], 2.).value();
					 });
		execute("changed", 2., n);
		test.measure("warm_update", Origin::context,
		             [&]
		             {
						 run.set(ports[0], 3.).value();
					 });
		if constexpr (HasReferenceRead<graph::Execution>)
			require(!stage.allocations, "warm scalar input allocated");
		execute("warm_changed", 3., n);
		if constexpr (HasReferenceRead<graph::Execution>)
			require(!stage.allocations, "warm scalar run allocated");
		test.finish();
	}

	template <typename Run>
	void read_array(Case& test, const Run& run, graph::Port<Samples> out)
	{
		std::optional<Samples> snapshot;
		test.measure("read", Origin::reader,
		             [&]
		             {
						 snapshot.emplace(run.read(out).value());
					 });
		require(snapshot->matches(5.) && stage.copies == 1, "snapshot must own one copy");
		if constexpr (HasReferenceRead<Run>)
		{
			test.measure("read_ref", Origin::reader,
			             [&]
			             {
							 const auto& view = run.read_ref(out).value().get();
							 require(view.matches(5.) && view.data.data() != snapshot->data.data(),
							         "reference contents");
						 });
			require(!stage.copies && !stage.moves && !stage.allocations, "reference materialized a copy");
		}
		test.measure("release_snapshot", Origin::reader,
		             [&]
		             {
						 snapshot.reset();
					 });
	}

	void array_case(std::size_t budget)
	{
		Case test{"array", Samples::count, budget};
		std::optional<graph::Recorder> recorder;
		graph::Port<Samples> input, out;
		graph::Port<double> gain, scalar;
		test.measure("record", Origin::builder,
		             [&]
		             {
						 auto& g = recorder.emplace();
						 input = g.input<Samples>("input");
						 gain = g.input<double>("gain");
						 auto offset = g.constant("offset", Samples{2.});
						 auto values = g.apply<Samples>(
							 "sum",
							 [](const Samples& a, const Samples& b)
							 {
								 const Scope scope{Origin::operation};
								 ++stage.operations;
								 Samples result{0.};
								 std::ranges::transform(a.data, b.data, result.data.begin(), std::plus<>{});
								 return result;
							 },
							 input, offset);
						 out = g.output("array", values);
						 scalar = g.apply<double>(
							 "scale",
							 [](const Samples& a, double v)
							 {
								 ++stage.operations;
								 return a.data.front() * v;
							 },
							 values, gain);
					 });
		test.measure("finalize", Origin::plan,
		             [&]
		             {
						 test.plan.emplace(recorder->finish().value());
					 });
		test.measure("release_builders", Origin::builder,
		             [&]
		             {
						 recorder.reset();
					 });
		test.prepare();
		auto& run = *test.run;
		test.measure("bind", Origin::context,
		             [&]
		             {
						 run.set(input, Samples{3.}).value();
						 run.set(gain, 1.).value();
					 });
		auto execute = [&](const char* label, double scale, std::size_t operations)
		{
			test.measure(label, Origin::context,
			             [&]
			             {
							 run.run(std::array{out.node, scalar.node}).value();
						 });
			require(stage.operations == operations && run.read(scalar).value() == 5. * scale, "array recomputation");
			require(operations == 2 ? stage.user_bytes >= Samples::count * sizeof(double) : stage.user_bytes == 0,
			        "user allocation");
			if constexpr (HasReferenceRead<graph::Execution>)
				require(stage.copies == 0, "executor copied payload");
		};
		execute("first", 1., 2);
		read_array(test, run, out);
		execute("unchanged", 1., budget ? 0 : 2);
		test.measure("update", Origin::context,
		             [&]
		             {
						 run.set(gain, 2.).value();
					 });
		execute("partial", 2., budget ? 1 : 2);
		test.finish();
	}
} // namespace probe

int main()
{
	try
	{
		probe::self_test();
		std::puts("case,size,budget,stage,allocations,aligned,requested,frees,peak,live,user_allocations,user_bytes,"
		          "builder_live,plan_live,context_live,user_live,reader_live,copies,moves,operations,evaluations,hits,"
		          "evictions,cache_bytes");
		for (std::size_t n : {1, 16, 256, 4096})
		{
			probe::chain(n, 0);
			if (n > 1)
				probe::chain(n, sizeof(double));
			probe::chain(n, n * sizeof(double));
		}
		probe::array_case(0);
		probe::array_case(1024 * 1024);
	}
	catch (const std::exception& error)
	{
		std::fprintf(stderr, "Graph probe failed: %s\n", error.what());
		return 1;
	}
}
