#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <future>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "almond/math/graph.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace graph;
		struct Counts
		{
			int live{}, copies{};
		};
		struct alignas(64) Sample
		{
			Counts& count;
			int value;
			Sample(Counts& c, int x) : count(c), value(x)
			{
				if (x == -3)
					throw std::domain_error("construction");
				++count.live;
			}
			Sample(const Sample& other) : Sample(other.count, other.value)
			{
				++count.copies;
			}
			Sample(Sample&& other) noexcept : count(other.count), value(other.value)
			{
				++count.live;
			}
			~Sample()
			{
				--count.live;
			}
		};
		using View = std::span<const int>;
		template <class T>
		concept CanRead = requires(T&& context, Port<int> p) {
			{
				std::forward<T>(context).read_ref(p).value().get()
			} -> std::same_as<const int&>;
		};
		template <class T>
		concept CanStore = requires(Recorder& g, T x) { g.constant("constant", x); };
		static_assert(CanRead<const Execution&> && !CanRead<Execution> && !CanRead<const Execution>);
		static_assert(!CanStore<View> && CanStore<std::vector<int>>);
		static_assert(!CanStore<std::reference_wrapper<const int>> && !CanStore<std::initializer_list<int>>);
		template <typename T>
		concept HasPort = requires { typename Port<T>; };
		static_assert(!HasPort<volatile int> && !HasPort<const double> && HasPort<std::span<const double>>);

		struct TrackedView
		{
			Counts& counters;
			bool& valid;
			~TrackedView()
			{
				valid = valid && counters.live > 0;
			}
		};
	} // namespace
} // namespace almond::math::tests

template <>
inline constexpr bool almond::math::graph::borrowed_value<almond::math::tests::TrackedView> = true;

template <>
struct almond::math::graph::CacheBytes<almond::math::tests::Sample>
{
	static auto measure(const almond::math::tests::Sample&) noexcept -> std::size_t
	{
		return sizeof(almond::math::tests::Sample);
	}
};

namespace almond::math::tests
{
	namespace
	{
		auto reverse_order(Counts& count) -> bool
		{
			bool valid = true;
			NodeBuilder nodes;
			RelationBuilder edges;
			auto view = nodes.borrowed_operation<TrackedView, Sample>("view", 0,
			                                                          [&](const Sample& s)
			                                                          {
																		  return TrackedView{s.count, valid};
																	  });
			auto owner = nodes.operation<Sample>("owner",
			                                     [&]
			                                     {
													 return Sample{count, 1};
												 });
			edges.connect(owner, view);
			{
				Execution run{finalize(nodes, edges).value()};
				if (!run.run(std::array{view.node}) || count.live != 1)
					return false;
			}
			return valid && !count.live;
		}
		auto rollback(Counts& count) -> bool
		{
			Recorder g;
			auto x = g.input<int>("x");
			auto a = g.apply<Sample>(
				"sample",
				[&](int i)
				{
					return Sample{count, i};
				},
				x);
			auto b = g.apply<int>(
				"check",
				[](const Sample& s) -> std::expected<int, Error>
				{
					if (s.value == -2)
						throw std::domain_error("consumer");
					if (s.value < 0)
						return std::unexpected(Error::domain);
					return s.value;
				},
				a);
			Execution run{g.finish().value()};
			const std::array outputs{a.node, b.node};
			for (int v : {-1, -2, -3})
			{
				run.set(x, v).value();
				try
				{
					auto result = run.run(outputs);
					if (v != -1 || result || result.error().node != b.node || result.error().reason != Error::domain)
						return false;
				}
				catch (const std::domain_error&)
				{
					if (v == -1)
						return false;
				}
				if (count.live || run.read_ref(a) || run.read_ref(b))
					return false;
				run.set(x, 7).value();
				if (!run.run(outputs) || run.read(b) != 7 || count.live != 1)
					return false;
			}
			return true;
		}

		auto growth(Counts& count) -> bool
		{
			Recorder g;
			auto start = g.input<int>("start");
			std::array<Port<Sample>, 257> nodes;
			std::array<NodeId, 257> outputs;
			std::array<const Sample*, 256> addresses{};
			nodes[0] = g.apply<Sample>(
				"initial",
				[&](int x)
				{
					return Sample{count, x};
				},
				start);
			outputs[0] = nodes[0].node;
			for (std::size_t i = 1; i < nodes.size(); ++i)
			{
				nodes[i] = g.apply<Sample>(
					"next",
					[&, i](const Sample& prev)
					{
						addresses[i - 1] = &prev;
						return Sample{count, prev.value + 1};
					},
					nodes[i - 1]);
				outputs[i] = nodes[i].node;
			}
			Execution run{g.finish().value()};
			for (int offset : {1, 2})
			{
				if (!run.set(start, offset) || count.live || !run.run(outputs) || count.live != 257)
					return false;
				for (std::size_t i = 0; i < nodes.size(); ++i)
				{
					const auto& v = run.read_ref(nodes[i]).value().get();
					if (v.value != offset + static_cast<int>(i) ||
					    reinterpret_cast<std::uintptr_t>(&v) % alignof(Sample) ||
					    (i < addresses.size() && &v != addresses[i]))
						return false;
				}
			}
			return true;
		}

		auto aliases(Counts& count, std::size_t budget) -> bool
		{
			Recorder g;
			auto x = g.input<Sample>("x");
			auto y = g.constant("offset", Sample{count, 2});
			auto value = g.apply<Sample>(
				"sum",
				[&](const Sample& a, const Sample& b)
				{
					return Sample{count, a.value + b.value};
				},
				x, y);
			auto guarded = g.guard(value,
			                       [](const Sample& s)
			                       {
									   return s.value > 0;
								   });
			auto a = g.output("a", guarded), b = g.output("b", value);
			Execution run{g.finish().value()};
			run.set_budget(budget);
			run.set(x, Sample{count, 3}).value();
			count.copies = 0;
			for (int i = 0; i < 2; ++i)
			{
				if (!run.run(std::array{a.node, b.node, a.node, value.node}))
					return false;
				auto address = &run.read_ref(value).value().get();
				if (address->value != 5 || &run.read_ref(a).value().get() != address ||
				    &run.read_ref(b).value().get() != address || run.statistics().bytes != budget || count.copies)
					return false;
			}
			if (run.evaluations(value.node) != (budget ? 1u : 2u))
				return false;
			const auto& ref = run.read_ref(a).value().get();
			run.set_budget(0);
			run.clear_cache();
			if (run.statistics().bytes || &run.read_ref(b).value().get() != &ref || ref.value != 5)
				return false;
			run.set(x, Sample{count, -4}).value();
			auto failed = run.run(std::array{a.node, b.node});
			return !failed && failed.error().reason == Error::record_again && !run.read_ref(a) && !run.read_ref(b);
		}

		auto slices(Counts& count, std::size_t budget) -> bool
		{
			using Samples = std::vector<Sample>;
			using Slice = std::span<const Sample>;
			Recorder g;
			auto x = g.input<int>("x");
			auto owner = g.apply<Samples>(
				"buffer",
				[&](int start)
				{
					Samples result;
					result.reserve(16);
					for (int i = 0; i < 16; ++i)
						result.emplace_back(count, start + i);
					return result;
				},
				x);
			auto view = g.apply_borrowed<Slice>(
				"view", 0,
				[](const Samples& v)
				{
					return Slice{v};
				},
				owner);
			auto tail = g.apply_borrowed<Slice>(
				"slice", 0,
				[&](Slice s)
				{
					return count.live == 16 ? s.subspan(2, 2) : Slice{};
				},
				view);
			auto total = g.apply<int>(
				"sum",
				[&](Slice s)
				{
					return count.live == 16 && s.size() == 2 ? s[0].value + s[1].value : -1;
				},
				tail);
			Execution run{g.finish().value()};
			run.set_budget(budget);
			run.set(x, 3).value();
			if (run.evaluate(total) != 11 || count.live || run.read_ref(tail))
				return false;
			for (int i = 0; i < 2; ++i)
			{
				if (!run.run(std::array{tail.node, total.node}) || count.live != 16 || run.read(total) != 11 ||
				    run.read_ref(tail).value().get().front().value != 5 || run.statistics().bytes > budget)
					return false;
			}
			run.clear_cache();
			return run.evaluations(owner.node) == 3 && count.live == 16 && run.set(x, 4) && !count.live;
		}

		auto external_views() -> bool
		{
			Recorder g;
			auto x = g.input<View>("input");
			auto offset = g.constant("offset", std::size_t{1});
			auto tail = g.apply_borrowed<View>(
				"tail", 1,
				[](std::size_t i, View v)
				{
					return v.subspan(i);
				},
				offset, x);
			auto first = g.apply<int>(
				"first",
				[](View v)
				{
					return v.front();
				},
				tail);
			std::array a{4, 5}, b{4, 5};
			Execution run{g.finish().value()};
			run.set_budget(1024);
			auto check = [&](const auto& data)
			{
				return run.run(std::array{tail.node, first.node}) &&
				       run.read_ref(tail).value().get().data() == &data[1] && run.read(first) == data[1];
			};
			if (!run.set_borrowed(x, a, Version{1, 1}) || !check(a) || !run.set_borrowed(x, b, Version{1, 1}) ||
			    !check(b))
				return false;
			b[1] = 7;
			if (!run.set_borrowed(x, b, Version{1, 2}) || !check(b) || !run.set_borrowed(x, b) || !check(b))
				return false;
			b[1] = 8;
			return check(b);
		}

		auto invalid_views() -> bool
		{
			for (bool missing : {false, true})
			{
				Recorder g;
				auto x = g.input<View>("input");
				auto copy = [](View v)
				{
					return v;
				};
				auto out = missing ? g.apply<View>("missing", copy, x) : g.apply_borrowed<View>("bad", 1, copy, x);
				auto plan = g.finish();
				if (plan || plan.error().reason != (missing ? Error::missing : Error::unknown) ||
				    plan.error().node != out.node)
					return false;
			}
			return true;
		}

		constexpr std::size_t depth = 257;
		auto chain(Recorder& g, Port<double> x) -> Port<double>
		{
			for (std::size_t i = 0; i < depth; ++i)
				x = g.apply<double>("negate", std::negate<>{}, x);
			return x;
		}

		auto full_invalidation() -> bool
		{
			Recorder g;
			auto x = g.input<double>("x");
			auto out = chain(g, x);
			Execution run{g.finish().value()};
			run.set_budget(depth * sizeof(double));
			for (int i = 1; i <= 3; ++i)
			{
				const auto pass = static_cast<std::size_t>(i);
				if (!run.set(x, i) || run.statistics().bytes || run.evaluate(out) != -i ||
				    run.statistics().bytes != depth * sizeof(double) || run.evaluate(out) != -i ||
				    run.statistics().evaluations != depth * pass || run.statistics().hits != pass ||
				    run.statistics().evictions)
					return false;
			}
			// A direct hit must publish the slot just like a fresh evaluation.
			const auto* published = &run.read_ref(out).value().get();
			run.clear_cache();
			return !run.statistics().bytes && &run.read_ref(out).value().get() == published && run.read(out) == -3.;
		}

		auto cached_output_order() -> bool
		{
			Recorder g;
			auto x = g.input<double>("x");
			auto a = g.apply<double>("negate", std::negate<>{}, x);
			auto b = g.apply<double>("square", std::multiplies<>{}, x, x);
			auto c = g.apply<double>("double", std::plus<>{}, x, x);
			Execution run{g.finish().value()};
			run.set_budget(2 * sizeof(double));
			// A direct hit makes a newer than b. Inserting c must evict b.
			if (!run.set(x, 3.) || run.evaluate(a) != -3. || run.evaluate(b) != 9. || run.evaluate(a) != -3. ||
			    run.evaluate(c) != 6. || run.evaluate(a) != -3. || run.statistics().evictions != 1 ||
			    run.statistics().hits != 2 || run.evaluations(a.node) != 1)
				return false;
			return run.evaluate(b) == 9. && run.evaluations(b.node) == 2 && run.statistics().evictions == 2 &&
			       run.set(x, 4.) && !run.statistics().bytes && run.evaluate(c) == 8.;
		}

		auto overlapping_inputs(bool fixed) -> bool
		{
			Recorder g;
			auto x = g.input<double>("x");
			auto left = chain(g, x);
			auto y = fixed ? g.constant("constant", 4.) : g.input<double>("y");
			auto right = chain(g, y);
			auto sum = g.apply<double>("sum", std::plus<>{}, left, right);
			auto joined = chain(g, sum);
			Execution run{g.finish().value()};
			run.set_budget((3 * depth + 1) * sizeof(double));
			if (!run.set(x, 1.) || (!fixed && !run.set(y, 4.)) || run.evaluate(joined) != 5. ||
			    run.statistics().evaluations != 3 * depth + 1)
				return false;

			// A request for the clean branch must not evaluate either dirty branch.
			if (!run.set(x, 2.) || run.statistics().bytes != depth * sizeof(double) || run.evaluate(right) != -4. ||
			    run.statistics().evaluations != 3 * depth + 1 || run.evaluate(joined) != 6. ||
			    run.statistics().evaluations != 5 * depth + 2 || run.evaluations(right.node) != 1)
				return false;
			if (fixed)
				return true;

			// Change both sources before the next request. The shared suffix runs once.
			if (run.evaluate(left) != -2. || !run.set(y, 8.) || run.statistics().bytes != depth * sizeof(double) ||
			    !run.set(x, 3.) || run.statistics().bytes || run.evaluate(joined) != 11.)
				return false;
			return run.statistics().evaluations == 8 * depth + 3 && run.evaluations(left.node) == 3 &&
			       run.evaluations(right.node) == 2 && run.evaluations(sum.node) == 3 &&
			       run.evaluations(joined.node) == 3;
		}

		auto snapshots() -> bool
		{
			using Values = std::vector<int>;
			auto built = record(
							 [](Recorder& g)
							 {
								 auto x = g.input<int>("x");
								 auto offsets = g.constant("offsets", Values{1, 2});
								 auto values = g.apply<Values>(
									 "values",
									 [factor = 3](int i, const Values& v)
									 {
										 return Values{i + v.front(), factor * i + v.back()};
									 },
									 x, offsets);
								 return std::pair{x, values};
							 })
			                 .value();
			auto [x, out] = built.ports;
			Execution first{built.plan}, second{built.plan};
			first.set_budget(1024);
			first.set(x, 2).value();
			second.set(x, 4).value();
			auto other = std::async(std::launch::async,
			                        [&]
			                        {
										return second.evaluate(out);
									});
			if (!first.run(std::array{out.node}) || other.get() != Values{5, 14})
				return false;
			const auto& ref = first.read_ref(out).value().get();
			auto snapshot = first.read(out).value();
			first.clear_cache();
			auto wrong = first.read_ref(Port<int>{out.node});
			return !wrong && wrong.error().reason == Error::type && ref == snapshot && ref.data() != snapshot.data() &&
			       first.set(x, 3) && !first.read_ref(out) && first.evaluate(out) == Values{4, 11} &&
			       snapshot == Values{3, 8};
		}
	} // namespace

	auto graph_lifetime() -> bool
	{
		Counts c;
		return reverse_order(c) && rollback(c) && !c.live && growth(c) && !c.live && aliases(c, 0) && !c.live &&
		       aliases(c, sizeof(Sample)) && !c.live && slices(c, 0) && !c.live && slices(c, 64) && !c.live &&
		       external_views() && invalid_views() && full_invalidation() && cached_output_order() &&
		       overlapping_inputs(true) && overlapping_inputs(false) && snapshots();
	}
} // namespace almond::math::tests
