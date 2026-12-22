#include "almond/math/fractals/subdivision.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_traversal() -> bool
	{
		using namespace fractals::recursive;
		std::array<Cell<3>, 100> first{};
		auto a = cells<3>(Menger{}, 6, {6, 100},
		                  [&](Path p, Cell<3> c)
		                  {
							  first.at(p.id) = c;
							  return p.level == 6 && c.denominator == 729;
						  });
		if (!a || a->complete() || a->total != 64000000 || a->emitted != 100 || first[0] == first[1])
			return false;
		bool same = true;
		auto b = cells<3>(Menger{}, 6, {},
		                  [&](Path p, Cell<3> c)
		                  {
							  same &= first.at(p.id) == c && p.parent(20) == Path{p.id / 20, 5};
							  return p.id != 99;
						  });
		return same && b && b->emitted == 100 && !b->complete() &&
		       !cells<3>(Menger{}, 6, {5},
		                 [](auto, auto)
		                 {
							 return true;
						 });
	}
} // namespace almond::math::tests
