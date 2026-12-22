#include "almond/math/geometry/roles.hpp"
#include "cases.hpp"
#include "graph_fixture.hpp"

namespace almond::math::tests
{
	auto fractal_graph() -> bool
	{
		using namespace orbits;
		using Point = geometry::Point<double>;
		constexpr auto init = [](Point x)
		{
			return x.coordinates()[0];
		};
		static_assert(graph::OperationFor<decltype(init), double, Point>);
		static_assert(!graph::OperationFor<decltype(init), double, geometry::Displacement<double>>);
		static_assert(!graph::OperationFor<decltype(init), double, geometry::Point<double, void, 4>>);
		const auto recording = graph::record(build);
		if (!recording || recording->plan.order().size() != recording->plan.steps().size())
			return false;
		const auto h = recording->ports;
		graph::Execution run(recording->plan);
		const std::array<Sample<C>, 3> data{{{42, C{}}, {43, C{1.}}, {99, C{4.}}}};
		const auto seeds = Seeds<C>::make(std::span{data}, 3).value();
		if (!bind_tile(run, h, seeds, 7))
			return false;
		const auto direct = julia(C{-1.}, seeds, {{1, 1}, 3, 7}, {});
		const auto& outputs = h.ports;
		if (!direct || !run.run(std::array{outputs.state.node, outputs.observation.node, outputs.contribution.node}))
			return false;
		const auto state = run.read(outputs.state);
		if (!state || state->transitions != 14 || state->lanes.back().id != 99 || state->lanes.back().value.index ||
		    run.read(outputs.observation) != project(*direct, 2.) ||
		    run.read(outputs.contribution) != sum(project(*direct, 2.)))
			return false;
		if (!run.set(h.request, Request{{1, 1}, 4, 7}))
			return false;
		const auto wrong = run.evaluate(outputs.state);
		return !wrong && wrong.error().reason == graph::Error::shape && wrong.error().node == outputs.state.node;
	}
} // namespace almond::math::tests
