#include "almond/math/fractals/chain.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_streams() -> bool
	{
		using namespace fractals;
		using namespace flame;
		using State = Chain<float, 2>;
		using M = Map<float, 2>;
		const auto choices = MapSelection::make(MapWeights::make(std::array{1., 3., 5.}).value()).value();
		std::array<M, 3> maps{};
		for (unsigned i = 0; i < 3; ++i)
		{
			maps[i].variations = {{Kind::linear, .5f}, {Kind::blur, .25f}};
			maps[i].color = i * .5f;
		}
		M final;
		final.variations = {{Kind::blur}};
		const Series<float, 2> base{choices, maps, {1, 2}, 7};
		auto observed = base;
		observed.final = &final;
		std::array<State, 2> first{}, second{};
		first[1].id = second[1].id = 19;
		std::array<std::vector<unsigned>, 2> a{}, b{};
		double sum = 0, other = 0;
		auto record = [](auto& indices, double& total)
		{
			return [&](unsigned id, unsigned step, unsigned map, const auto& sample)
			{
				indices[id != 0].push_back(step * 4 + map);
				total += sample.position.coordinates()[0];
			};
		};
		for (auto& c : first)
			if (!base.advance(c, 37, record(a, sum)))
				return false;
		for (unsigned j : {1u, 0u})
			for (auto count : {2u, 13u, 22u})
				if (!observed.advance(second[j], count, record(b, other)))
					return false;
		if (a != b || sum == other || a[0].size() != 30 || a[0][0] / 4 != 7)
			return false;
		for (unsigned i = 0; i < 2; ++i)
		{
			auto& x = first[i];
			auto& y = second[i];
			if (x.next != 37 || x.previous != y.previous || x.point.color != y.point.color || x.rejected ||
			    linalg::length(x.point.position.coordinates() - y.point.position.coordinates()) != 0)
				return false;
		}
		Source draw{{1, 2}, 3, 4};
		const auto w = draw(0, 5);
		draw.observation = true;
		if (w == draw(0, 5) || w == draw(1, 5))
			return false;
		draw.observation = false;
		draw.retry = 1;
		if (w == draw(0, 5) || valid_slots(1u << 28))
			return false;
		auto ignore = [](auto...) {};
		State edge{};
		edge.next = UINT32_MAX;
		if (base.advance(edge, 2, ignore) || edge.next != UINT32_MAX || !base.advance(edge, 1, ignore) ||
		    base.advance(edge, 1, ignore))
			return false;
		for (auto& m : maps)
			m.opacity = 0;
		State invisible{};
		if (!base.advance(invisible, 37, ignore) || invisible.point.opacity != 0 ||
		    invisible.previous != first[0].previous ||
		    linalg::length(invisible.point.position.coordinates() - first[0].point.position.coordinates()) != 0)
			return false;
		return true;
	}
} // namespace almond::math::tests
