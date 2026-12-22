#include <array>
#include <future>
#include <stdexcept>

#include "almond/math/geometry/roles.hpp"
#include "almond/math/graph.hpp"
#include "almond/math/graph/storage.hpp"
#include "almond/math/numbers.hpp"
#include "almond/math/tensor/product.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace graph;
		struct World;
		struct View;
		auto pool_lifetime() -> bool
		{
			namespace slots = graph::internal;
			struct alignas(64) Item
			{
				int& live;
				Item(int& count, bool fail) : live(count)
				{
					if (fail)
						throw std::domain_error("construction");
					++live;
				}
				Item(const Item&) = delete;
				~Item()
				{
					--live;
				}
			};
			auto invalid = slots::type_ops<Item>;
			invalid.size = std::numeric_limits<std::size_t>::max();
			try
			{
				slots::Pool pool;
				pool.configure(invalid);
				return false;
			}
			catch (const std::bad_array_new_length&)
			{}
			int live = 0;
			{
				slots::Pool pool;
				pool.configure(slots::type_ops<Item>);
				std::array<slots::Slot, 65> values;
				auto make = [&]
				{
					return Item{live, false};
				};
				const void* first = nullptr;
				for (auto& value : values)
				{
					value.bind(pool);
					value.construct<Item>(make);
					if (!first)
						first = value.address();
					if (reinterpret_cast<std::uintptr_t>(value.address()) % alignof(Item) != 0)
						return false;
				}
				try
				{
					values.front().construct<Item>(
						[&]
						{
							return Item{live, true};
						});
					return false;
				}
				catch (const std::domain_error&)
				{}
				if (values.front().address() != first || live != 65)
					return false;
				values.front().reset();
				values.front().construct<Item>(make);
				if (values.front().address() != first || live != 65)
					return false;
			}
			return live == 0;
		}
		using Shift = geometry::Displacement<float, World>;
		template <typename T, std::size_t I>
		concept Connects = requires(RelationBuilder& edges, Port<T> source, Operation<Shift, Shift> op) {
			edges.connect(source, op.template input<I>());
		};
		static_assert(Connects<Shift, 0> && !Connects<Shift, 1>);
		static_assert(!Connects<geometry::Point<float, World>, 0> && !Connects<geometry::Displacement<float, View>, 0>);
		static_assert(OperationFor<std::plus<>, double, double, double>);
		static_assert(!OperationFor<std::plus<>, int, double, double> && !OperationFor<std::plus<>, double, double>);

		auto typed_connections() -> bool
		{
			struct Pair
			{
				double a, b;
			};
			const auto combine = [scale = 2.](double x, int y) -> std::expected<Pair, Error>
			{
				if (y == 0)
					return std::unexpected(Error::domain);
				return Pair{x * scale, x / y};
			};
			auto sum = [](const Pair& p)
			{
				return p.a + p.b;
			};
			NodeBuilder nodes;
			RelationBuilder edges;
			auto result = nodes.typed_operation<double, Pair>("sum", sum);
			auto pair = nodes.typed_operation<Pair, double, int>("pair", combine);
			auto x = nodes.input<double>("x");
			auto y = nodes.input<int>("y");
			edges.connect(pair.result, result.input<0>());
			edges.connect(y, pair.input<1>());
			edges.connect(x, pair.input<0>());
			Execution run{finalize(nodes, edges).value()};
			nodes.reset();
			Recorder r;
			auto a = r.input<double>("x");
			auto b = r.input<int>("y");
			auto port = r.apply<double>("sum", sum, r.apply<Pair>("pair", combine, a, b));
			Execution recorded{r.finish().value()};
			if (!run.set(x, 4.) || !run.set(y, 2) || !recorded.set(a, 4.) || !recorded.set(b, 2) ||
			    run.evaluate(result.result) != 10. || recorded.evaluate(port) != 10. || !run.set(y, 0))
				return false;
			auto bad = run.evaluate(result.result);
			return !bad && bad.error().reason == Error::domain && bad.error().node == pair.result.node &&
			       !run.read(result.result);
		}
		template <std::size_t N>
		auto spatial_shape() -> bool
		{
			using P = geometry::Point<float, World, N>;
			using D = geometry::Displacement<float, World, N>;
			const std::vector<std::size_t> shape{N};
			return describe<P>().shape == shape && describe<D>().shape == shape &&
			       compatible(describe<P>(), describe<D>()) == std::unexpected(Error::role);
		}
		auto descriptors() -> bool
		{
			Identity owner, other;
			const auto first = owner.id(0);
			if (!owner.validate(first, 1) || other.validate(first, 1).error().reason != Error::foreign)
				return false;
			++owner.generation;
			using Point = geometry::Point<float, World>;
			using Rectangle = tensor::Value<double, VectorSpace<2>, dual_t<VectorSpace<3>>>;
			struct Plain {};
			if (!spatial_shape<2>() || !spatial_shape<3>() || !spatial_shape<4>() || !spatial_shape<8>() ||
			    describe<Rectangle>().shape != std::vector<std::size_t>{2, 3} || !describe<Plain>().shape.empty())
				return false;
			return owner.validate(first, 1).error().reason == Error::stale &&
			       owner.validate(owner.id(1), 1).error().reason == Error::unknown &&
			       compatible(describe<Point>(), describe<geometry::Displacement<float, World>>()) ==
			           std::unexpected(Error::role) &&
			       compatible(describe<Point>(), describe<geometry::Point<float, View>>()) ==
			           std::unexpected(Error::space) &&
			       compatible(describe<linalg::Vec3<float>>(), describe<linalg::Vec2<float>>()) ==
			           std::unexpected(Error::shape) &&
			       compatible(describe<linalg::Vec3<float>>(), describe<linalg::Vec3<double>>()) ==
			           std::unexpected(Error::type);
		}
		auto builders() -> bool
		{
			NodeBuilder nodes;
			RelationBuilder edges;
			using Q = linalg::Quat<double>;
			const auto i = nodes.constant("i", Q{0, 1, 0, 0});
			const auto j = nodes.constant("j", Q{0, 0, 1, 0});
			const auto product = nodes.operation<Q, Q, Q>("product", std::multiplies<>{});
			const auto evaluate = [&](auto a, auto b)
			{
				edges.reset();
				edges.connect(b, product, 1);
				edges.connect(a, product, 0);
				Execution run{finalize(nodes, edges).value()};
				return run.evaluate(product).value();
			};
			const Q k{0, 0, 0, 1};
			return evaluate(i, j) == k && evaluate(j, i) == -k && evaluate(i, i) == Q{-1, 0, 0, 0} &&
			       edges.relations().size() == 2;
		}
		auto validation() -> bool
		{
			NodeBuilder nodes, foreign;
			RelationBuilder edges;
			const auto stale = nodes.input<float>("old");
			nodes.reset();
			const auto x = nodes.input<float>("x");
			const auto a = nodes.operation<float, float>("a", std::negate<>{});
			const auto b = nodes.operation<float, float>("b", std::negate<>{});
			auto invalid = [&](Error error, NodeId id, std::size_t slot = 0)
			{
				auto plan = finalize(nodes, edges);
				edges.reset();
				return !plan && plan.error().reason == error && plan.error().node == id && plan.error().slot == slot;
			};
			if (!invalid(Error::missing, a.node))
				return false;
			edges.connect(x, a);
			edges.connect(x, a);
			if (!invalid(Error::duplicate, a.node))
				return false;
			edges.connect(a, b);
			edges.connect(b, a);
			const auto cycle = finalize(nodes, edges);
			edges.reset();
			if (cycle || cycle.error().reason != Error::cycle ||
			    (cycle.error().node != a.node && cycle.error().node != b.node))
				return false;
			edges.connect(x, a, 2);
			if (!invalid(Error::unknown, a.node, 2))
				return false;
			edges.connect(stale, a);
			if (!invalid(Error::stale, stale.node))
				return false;
			const auto other = foreign.input<float>("other");
			edges.connect(other, a);
			if (!invalid(Error::foreign, other.node))
				return false;
			edges.connect(nodes.input<double>("double"), a);
			if (!invalid(Error::type, a.node))
				return false;
			const auto out = nodes.output<geometry::Point<float, World>>("out");
			edges.connect(nodes.input<geometry::Point<float, World, 4>>("4D"), out);
			if (!invalid(Error::shape, out.node))
				return false;
			edges.connect(nodes.input<geometry::Point<double, World>>("fp64"), out);
			if (!invalid(Error::type, out.node))
				return false;
			struct Distinct
			{
				using coefficient_type = float;
			};
			edges.connect(nodes.input<Distinct>("distinct"), a);
			if (!invalid(Error::type, a.node))
				return false;
			edges.connect(nodes.input<geometry::Point<float, View>>("view"), out);
			if (!invalid(Error::space, out.node))
				return false;
			edges.connect(nodes.input<geometry::Displacement<float, World>>("shift"), out);
			if (!invalid(Error::role, out.node))
				return false;
			edges.connect(x, out);
			return invalid(Error::shape, out.node);
		}
		auto selection() -> bool
		{
			NodeBuilder nodes;
			RelationBuilder edges;
			const auto out = nodes.output<double>("result");
			const auto a = nodes.operation<double, double, double>("square", std::multiplies<>{});
			const auto b = nodes.operation<double, double>("fail",
			                                               [](double) -> std::expected<double, Error>
			                                               {
															   return std::unexpected(Error::domain);
														   });
			const auto x = nodes.input<double>("x");
			edges.connect(x, a);
			edges.connect(x, a, 1);
			edges.connect(x, b);
			edges.connect(a, out);
			const auto plan = finalize(nodes, edges);
			if (!plan)
				return false;
			nodes.reset();
			edges.reset();
			const auto good = plan->required(std::array{out.node});
			const auto both = plan->required(std::array{out.node, b.node});
			Execution run{*plan};
			if (!run.set(x, 2.) || run.evaluate(out) != 4. || run.evaluations(b.node) != 0 ||
			    !run.run(std::array{out.node, x.node, out.node}) || run.read(x) != 2. || run.read(out) != 4. ||
			    !run.run(std::array{x.node, out.node}) || run.evaluations(a.node) != 3 || run.evaluations(b.node) != 0)
				return false;
			return good && *good == std::vector<std::size_t>{x.node.index, a.node.index, out.node.index} && both &&
			       both->size() == 4 && plan->steps()[x.node.index].consumers.size() == 2 &&
			       plan->steps()[a.node.index].operands.size() == 2;
		}
		auto execution() -> bool
		{
			NodeBuilder nodes;
			RelationBuilder edges;
			const auto x = nodes.input<double>("x");
			const auto a = nodes.operation<double, double, double>("square", std::multiplies<>{});
			const auto b = nodes.operation<double, double>("inverse",
			                                               [](double v) -> std::expected<double, Error>
			                                               {
															   if (v == 0)
																   return std::unexpected(Error::domain);
															   return 1 / v;
														   });
			const auto out = nodes.output<double>("result");
			edges.connect(x, a);
			edges.connect(x, a, 1);
			edges.connect(x, b);
			edges.connect(a, out);
			const auto plan = finalize(nodes, edges);
			if (!plan)
				return false;
			Execution first{*plan}, second{*plan};
			if (first.evaluate(out) || !first.set(x, 0) || !second.set(x, 0))
				return false;
			auto good = std::async(std::launch::async,
			                       [&]
			                       {
									   return first.evaluate(out);
								   });
			auto bad = std::async(std::launch::async,
			                      [&]
			                      {
									  return second.run(std::array{out.node, b.node});
								  });
			const auto failure = bad.get();
			if (good.get() != 0.0 || failure || failure.error().node != b.node ||
			    failure.error().reason != Error::domain || second.read(out))
				return false;
			if (!second.set(x, 4) || !second.run(std::array{out.node, b.node, x.node}))
				return false;
			const auto snapshot = second.read(out);
			Port<int> wrong_input{x.node}, wrong_output{out.node};
			if (second.set(wrong_input, 6).error().reason != Error::type ||
			    second.read(wrong_output).error().reason != Error::type ||
			    second.read_ref(wrong_output).error().reason != Error::type ||
			    second.evaluate(wrong_output).error().reason != Error::type || second.read(out) != 16.0)
				return false;
			return snapshot == 16.0 && second.read(x) == 4.0 && second.read(b) == 0.25 && !second.read(a) &&
			       second.set(x, 5) && second.evaluate(out) == 25.0 && snapshot == 16.0 && first.read(out) == 0.0;
		}
		auto recording() -> bool
		{
			int calls = 0;
			auto trace = record(
				[&](Recorder& g)
				{
					++calls;
					auto x = g.input<std::vector<double>>("point");
					auto checked = g.guard(x,
					                       [](const auto& data)
					                       {
											   return data.size() == 1 && data.front() > 0;
										   });
					auto y = g.apply<double>(
						"square",
						[](const auto& data)
						{
							return data.front() * data.front();
						},
						checked);
					return std::pair{x, g.output("result", y)};
				});
			if (!trace)
				return false;
			const auto [x, y] = trace->ports;
			Execution run{trace->plan};
			if (!run.set(x, {1}) || run.evaluate(y) != 1.0 || !run.set(x, {-1}))
				return false;
			const auto other = run.evaluate(y);
			if (other || other.error().reason != Error::record_again || !run.set(x, {1, 2}))
				return false;
			const auto shape = run.evaluate(y);
			return !shape && shape.error().reason == Error::record_again && calls == 1;
		}
		auto ownership() -> bool
		{
			auto recorded = record(
				[](Recorder& g)
				{
					std::vector<double> factors{2, 3};
					auto x = g.input<double>("x");
					auto weights = g.constant("weights", factors);
					auto result = g.apply<double>(
						"affine",
						[](double v, const std::vector<double>& w)
						{
							return v * w.at(0) + w.at(1);
						},
						x, weights);
					return std::pair{x, result};
				});
			if (!recorded)
				return false;
			Execution run{recorded->plan};
			auto [x, y] = recorded->ports;
			return run.set(x, 2) && run.evaluate(y) == 7.0 && run.set(x, -3) && run.evaluate(y) == -3.0;
		}
		auto versions() -> bool
		{
			Recorder g;
			auto data = g.input<std::span<const double>>("external");
			auto factor = g.input<double>("passive");
			auto scaled = g.apply<double>(
				"product",
				[](std::span<const double> v, double a)
				{
					return v.front() * a;
				},
				data, factor);
			auto other = g.apply<double>("negate", std::negate<>{}, scaled);
			Execution run{g.finish().value()};
			run.set_budget(128);
			std::array values{2.0};
			if (!run.set(factor, 3) || !run.set_borrowed(data, values, Version{1, 1}) || run.evaluate(other) != -6.0)
				return false;
			values[0] = 4;
			if (!run.set_borrowed(data, values, Version{1, 2}) || run.evaluate(scaled) != 12.0 ||
			    run.evaluate(other) != -12.0)
				return false;
			if (!run.set(factor, 2) || run.evaluate(other) != -8.0 || !run.set(data, values))
				return false;
			values[0] = 5;
			if (run.evaluate(other) != -10.0)
				return false;
			values[0] = 6;
			return run.evaluate(other) == -12.0;
		}
		auto measured_cache() -> bool
		{
			using Data = std::vector<int>;
			struct Unknown
			{
				Data values;
			};
			static_assert(graph::internal::container_bytes(16, std::numeric_limits<std::size_t>::max(), 2) == 0);
			Recorder r;
			auto source = r.input<int>("x");
			auto v = r.apply<Data>(
				"reserve",
				[](int x)
				{
					Data data;
					data.reserve(16);
					data.push_back(x);
					return data;
				},
				source);
			auto u = r.apply<Unknown>(
				"unknown",
				[](const Data& d)
				{
					return Unknown{d};
				},
				v);
			Execution run{r.finish().value()};
			run.set(source, 5).value();
			if (!run.run(std::array{v.node}))
				return false;
			const auto bytes = sizeof(Data) + sizeof(int) * run.read_ref(v).value().get().capacity();
			run.set_budget(bytes - 1);
			if (run.evaluate(v) != Data{5} || run.statistics().bytes || run.statistics().bypasses != 1)
				return false;
			run.set_budget(bytes);
			if (!run.evaluate(u) || run.statistics().bytes != bytes || run.statistics().bypasses != 2)
				return false;
			Execution moved{run.plan()};
			moved = std::move(run);
			return moved.evaluate(u).value().values == Data{5} && moved.evaluations(v.node) == 3 &&
			       moved.evaluations(u.node) == 2 && moved.statistics().hits == 1;
		}
		auto cache_limits() -> bool
		{
			Recorder graph;
			auto x = graph.input<double>("x");
			auto y = graph.input<double>("y");
			auto a = graph.apply<double>("square", std::multiplies<>{}, x, x);
			auto b = graph.apply<double>(
				"inverse",
				[](double v) -> std::expected<double, Error>
				{
					if (v == 0)
						return std::unexpected(Error::domain);
					return 1 / v;
				},
				y);
			auto result = graph.apply<double>("sum", std::plus<>{}, a, b);
			const auto plan = graph.finish().value();
			Execution run{plan};
			if (!run.set(x, 3) || !run.set(y, 2))
				return false;
			run.set_budget(3 * sizeof(double));
			if (run.evaluate(result) != 9.5 || run.evaluate(result) != 9.5 || run.statistics().hits != 1 ||
			    run.statistics().evaluations != 3)
				return false;
			if (!run.set(y, 4) || run.evaluate(result) != 9.25 || run.evaluations(a.node) != 1 ||
			    run.evaluations(b.node) != 2)
				return false;
			run.set_budget(sizeof(double));
			if (run.statistics().evictions == 0 || run.statistics().bytes > sizeof(double) ||
			    run.evaluate(result) != 9.25)
				return false;
			run.clear_cache();
			if (run.statistics().bytes != 0 || run.evaluate(result) != 9.25 || run.statistics().bytes > sizeof(double))
				return false;
			if (!run.set(y, 0) || run.evaluate(result) || run.read(result))
				return false;
			run.set_budget(0);
			if (!run.set(y, 1) || run.evaluate(result) != 10.0 || run.evaluate(result) != 10.0)
				return false;
			return run.statistics().bytes == 0 && run.statistics().peak_bytes == 3 * sizeof(double);
		}
		auto failed_run() -> bool
		{
			Recorder g;
			auto x = g.input<double>("x");
			auto negated = g.apply<double>("negate", std::negate<>{}, x);
			auto checked = g.apply<double>(
				"positive",
				[](double a)
				{
					if (a < 0)
						throw std::domain_error("negative");
					return a;
				},
				negated);
			Execution run{g.finish().value()};
			run.set_budget(sizeof(double));
			run.set(x, 1).value();
			try
			{
				run.run(std::array{negated.node, checked.node}).value();
				return false;
			}
			catch (const std::domain_error&)
			{
				if (run.read(negated) || run.read(checked))
					return false;
			}
			run.set(x, -2).value();
			return run.evaluate(checked) == 2 && run.evaluate(checked) == 2 && run.statistics().bytes == sizeof(double);
		}
		auto pinned_cache() -> bool
		{
			Recorder graph;
			auto x = graph.input<double>("x"), y = graph.input<double>("y");
			auto a = graph.apply<double>("a", std::negate<>{}, x);
			auto b = graph.apply<double>("b", std::negate<>{}, y);
			auto result = graph.apply<double>("sum", std::plus<>{}, a, b);
			Execution run{graph.finish().value()};
			run.set_budget(sizeof(double));
			run.set(x, 2.).value();
			run.set(y, 3.).value();
			// b is pinned even though evaluating a evicts b before the sum consumes it.
			if (run.evaluate(b) != -3 || !run.run(std::array{result.node, result.node, b.node}) ||
			    run.read(result) != -5 || run.read(b) != -3 || run.evaluations(b.node) != 1)
				return false;
			run.clear_cache();
			if (run.read(result) != -5 || run.read(b) != -3 || run.statistics().bytes)
				return false;
			run.set_budget(3 * sizeof(double));
			for (int i = 1; i <= 100; ++i)
			{
				run.set(x, i).value();
				run.set(y, i * 2.).value();
				if (run.evaluate(result) != -3. * i || run.evaluate(result) != -3. * i ||
				    run.statistics().bytes != 3 * sizeof(double))
					return false;
			}
			return !run.read(b) && run.statistics().hits >= 101;
		}
	} // namespace
	auto graph_contracts() -> bool
	{
		return pool_lifetime() && typed_connections() && failed_run() && pinned_cache() && descriptors() &&
		       measured_cache() && cache_limits() && versions() && ownership() && recording() && execution() &&
		       selection() && validation() && builders();
	}
} // namespace almond::math::tests
