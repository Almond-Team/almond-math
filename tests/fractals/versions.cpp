#include "cases.hpp"
#include "graph_fixture.hpp"

namespace almond::math::tests
{
	auto fractal_versions() -> bool
	{
		using namespace orbits;
		graph::Recorder recording;
		const auto h = build(recording);
		const auto view = borrow_lanes(recording, h.ports.state);
		const auto plan = recording.finish().value();
		Tile tile;
		tile.lanes.reserve(11);
		if (graph::CacheBytes<Tile>::measure(tile) != sizeof(tile) + tile.lanes.capacity() * sizeof(tile.lanes[0]))
			return false;
		for (std::size_t bytes : {0, 1, 8192})
		{
			std::array<Sample<C>, 3> data{{{11, C{}}, {12, C{1.}}, {13, C{2.}}}};
			const auto a = Seeds<C>::make(std::span<const Sample<C>>{data}, 2).value();
			const auto b = Seeds<C>::make(std::span<const Sample<C>>{data}, 2, 2).value();
			graph::Execution run(plan);
			run.set_budget(bytes);
			if (!bind_tile(run, h, a, 1))
				return false;
			const auto read = [&](double v)
			{
				const auto result = run.evaluate(view);
				return result && result->size() == 2 && result->back().value.last == C{v};
			};
			if (!read(0.) || !read(0.) || run.evaluations(h.ports.state.node) != (bytes == 8192 ? 1 : 2))
				return false;
			if (bytes == 1 && !run.statistics().bypasses)
				return false;
			if (!bind_seeds(run, h.input, b, graph::Version{1, 2}) || !read(3.))
				return false;
			data[2].value = C{};
			if (!bind_seeds(run, h.input, b, graph::Version{2, 2}) || !read(-1.))
				return false;
			if (!bind_seeds(run, h.input, b) || !read(-1.))
				return false;
			data[2].value = C{1.};
			if (!read(0.) || run.statistics().peak_bytes > bytes)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
