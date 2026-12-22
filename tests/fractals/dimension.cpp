#include "almond/math/dynamics/dimension.hpp"
#include "almond/math/fractals/cells.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_dimension() -> bool
	{
		using namespace dynamics;
		using namespace fractals::recursive;
		auto pts = std::array{linalg::make_vec(0.), linalg::make_vec(1.), linalg::make_vec(3.)};
		std::array d{1., 2., 3.};
		auto pairs = dynamics::dimension<1>(pts, d, Scaling::unordered_pairs, 0, 3);
		if (!pairs || pairs->population != 3 || pairs->counts != std::vector<std::uint64_t>{1, 2, 3} || pairs->slope ||
		    dynamics::dimension<1>(pts, d, Scaling::boxes, 0, 1)->slope)
			return false;
		std::vector<linalg::Vec2<double>> xs;
		auto r = simplices<2>(Triangle{}, 9, {},
		                      [&](Path, auto s)
		                      {
								  xs.push_back(linalg::make_vec(s.vertices[0][0], s.vertices[0][1]));
								  return true;
							  });
		std::array h{1. / 128, 1. / 64, 1. / 32, 1. / 16, 1. / 8};
		auto a = dynamics::dimension<2>(xs, h, Scaling::boxes, 0, 5);
		auto b = dynamics::dimension<2>(xs, h, Scaling::boxes, 0, 5, linalg::make_vec(.5, .5));
		double exact = std::log2(3.);
		return r && a && b && a->status == FitStatus::estimated && a->slope && std::abs(*a->slope - exact) < 1e-10 &&
		       a->counts != b->counts && b->slope && std::abs(*b->slope - exact) < .15;
	}
} // namespace almond::math::tests
