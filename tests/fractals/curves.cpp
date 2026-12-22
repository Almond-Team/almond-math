#include "almond/math/fractals/curves.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_curves() -> bool
	{
		using namespace fractals::recursive;
		for (auto f : {Curve::cantor, Curve::koch, Curve::dragon, Curve::hilbert, Curve::peano})
		{
			for (unsigned k = 0; k <= 3; ++k)
			{
				XY end{};
				bool valid = true;
				unsigned i = 0;
				auto a =
					curve(f, k, {},
					      [&](Path p, Segment s)
					      {
							  if (p.id != i++ || (p.id && f != Curve::cantor && linalg::length(end - s.a) > 1e-12))
								  valid = false;
							  if (k == 0 || k == 1)
							  {
								  if (k == 0 && s.b[0] != 1)
									  valid = false;
								  if (!p.id && k == 1 &&
								      ((f == Curve::hilbert && s.b[1] <= s.a[1]) ||
								       (f == Curve::peano && s.b[0] <= s.a[0]) || (f == Curve::dragon && s.b[1] != .5)))
									  valid = false;
							  }
							  end = s.b;
							  return true;
						  });
				auto count = *power(f == Curve::koch || f == Curve::hilbert ? 4 : f == Curve::peano ? 9 : 2, k);
				if (k && (f == Curve::hilbert || f == Curve::peano))
					--count;
				if (!a || !valid || i != count || !a->complete())
					return false;
			}
		}
		XY end{};
		auto s = snowflake(2, {},
		                   [&](Path, Segment x)
		                   {
							   if (linalg::length(end - x.a) > 1e-12)
								   return false;
							   end = x.b;
							   return true;
						   });
		return s && s->emitted == 48 && linalg::length(end) == 0 &&
		       pythagoras(
				   3, {},
				   [](Path p, auto v)
				   {
					   return p.level || v[2][1] == 1;
				   })->emitted == 15;
	}
} // namespace almond::math::tests
