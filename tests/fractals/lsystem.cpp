#include "almond/math/fractals/lsystem.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_lsystem() -> bool
	{
		using namespace fractals::recursive;
		LSystem l{"F", {{'F', "F[+F]F"}}, 1, std::acos(-1.) / 2};
		std::array<Segment, 3> s;
		auto r = l.draw(1, {2, 6},
		                [&](Path p, Segment a)
		                {
							s.at(p.id) = a;
							return true;
						});
		if (!r || r->emitted != 3 || s[1].b[1] != 1 || s[2].a[0] != 1 || s[2].a[1] != 0 || s[2].b[0] != 2 ||
		    s[2].b[1] != 0 || l.expand(1, {2, 5}))
			return false;
		if (LSystem{"AB", {{'A', "B"}, {'B', "A"}}}.expand(1, {}) != "BA")
			return false;
		auto visit = [](auto, auto)
		{
			return true;
		};
		l.stack_limit = 0;
		return !l.draw(1, {}, visit) && !LSystem{"F]"}.draw(0, {}, visit) && !LSystem{"[F"}.draw(0, {}, visit);
	}
} // namespace almond::math::tests
