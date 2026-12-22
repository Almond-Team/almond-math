#include "almond/math/fractals/instances.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_instances() -> bool
	{
		using namespace fractals::recursive;
		auto h = instances<3>(Hypercube<3>{}, 2, {}, 64 * sizeof(Cell<3>));
		if (!h || instances<3>(Menger{}, 6, {}, 10000) || instances<3>(Hypercube<3>{}, 2, {5, 32}, SIZE_MAX))
			return false;
		std::vector<Instance<3>> unfolded;
		if (!h->expand(
				  [&](auto v)
				  {
					  unfolded.push_back(v);
					  return true;
				  })
		         .complete())
			return false;
		bool correct = true;
		auto r = cells<3>(Hypercube<3>{}, 2, {},
		                  [&](Path p, Cell<3> c)
		                  {
							  auto v = unfolded.at(p.id);
							  correct &= v.path == p && v.cell == c && h->rule(*h->at(*p.parent(8)), p.id % 8) == c;
							  return true;
						  });
		auto s = shell(std::span(unfolded).first(2));
		if (!correct || !r || !s || s->faces.size() != 10 || s->vertices.size() != 12 || shell(unfolded, 20))
			return false;
		std::array<unsigned, 12> masks{};
		for (auto& f : s->faces)
		{
			unsigned on = 0;
			for (auto id : f.vertices)
			{
				masks[id] |= 1u << f.owner.id;
				on += s->vertices[id][0] == 1;
			}
			if (on == 4)
				return false;
		}
		return std::ranges::count(masks, 3) == 4;
	}
} // namespace almond::math::tests
