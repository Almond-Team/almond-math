#include "almond/math/fractals/cells.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_cells() -> bool
	{
		using namespace fractals::recursive;
		auto check = [](Path, auto v)
		{
			return v.vertices[1][0] - v.vertices[0][0] == .25;
		};
		auto a = simplices<2>(Triangle{}, 2, {}, check);
		auto b = simplices<3>(Tetrahedron{}, 2, {}, check);
		auto grid = [](Path, auto c)
		{
			return c.denominator == 9;
		};
		auto sum = 0.;
		auto d = simplices<4>(SimplexSplit<4>{}, 1, {},
		                      [&](Path p, auto c)
		                      {
								  sum += c.vertices[p.id][0];
								  return true;
							  });
		unsigned calls = 0;
		return a->emitted == 9 && b->emitted == 16 && d->emitted == 5 && sum == 1 &&
		       cells<2>(Carpet{}, 2, {}, grid)->emitted == 64 && cells<3>(Menger{}, 2, {}, grid)->emitted == 400 &&
		       cells<5>(
				   Hypercube<5>{}, 2, {},
				   [](Path, auto c)
				   {
					   return c.denominator == 4;
				   })->emitted == 1024 &&
		       !cells<4>(Hypercube<4>{}, 16, {},
		                 [&](Path, auto)
		                 {
							 ++calls;
							 return true;
						 }) &&
		       !calls;
	}
} // namespace almond::math::tests
