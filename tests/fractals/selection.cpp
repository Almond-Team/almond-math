#include "cases.hpp"
#include "graph_fixture.hpp"

namespace almond::math::tests
{
	auto fractal_selection() -> bool
	{
		using namespace orbits;
		graph::Recorder recording;
		const auto h = build(recording);
		unsigned calls = 0;
		const auto bad = recording.apply<Tile>(
			"Newton with invalid tolerance",
			[&](Request) -> std::expected<Tile, graph::Error>
			{
				++calls;
				return std::unexpected(graph::Error::domain);
			},
			h.request);
		const std::array branches{h.ports.state, bad};
		graph::Execution run(recording.finish().value());
		const auto count = run.plan().steps().size();
		const std::array<Sample<C>, 2> data{{{1, C{}}, {2, C{1.}}}};
		const auto seeds = Seeds<C>::make(std::span{data}, 2).value();
		if (!bind_tile(run, h, seeds, 3))
			return false;
		for (const auto steps : {3u, 7u, 24u})
		{
			const C p{steps == 7 ? -.5 : -1.};
			Request request{{steps, 1}, 2, steps};
			if (!run.set(h.parameter, p) || !run.set(h.request, request))
				return false;
			const auto value = run.evaluate(branches.at(0));
			const auto expected = julia(p, seeds, request, {});
			if (!value || !expected || project(*value, 1.) != project(*expected, 1.) ||
			    run.plan().steps().size() != count || calls || run.evaluations(bad.node) ||
			    run.evaluations(h.ports.observation.node))
				return false;
		}
		if (!run.set(h.request, Request{{1, 1}, 2, 3, 42}))
			return false;
		const auto rejected = run.evaluate(branches.at(0));
		if (rejected || rejected.error().reason != graph::Error::record_again ||
		    run.evaluations(h.ports.state.node) != 3 || calls)
			return false;
		const auto other = run.evaluate(branches.at(1));
		return !other && other.error().reason == graph::Error::domain && calls == 1;
	}
} // namespace almond::math::tests
