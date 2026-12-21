#include "almond/math/coordinates/differential.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool chart_derivatives()
	{
		using namespace coordinates;
		auto c = polar<double, void, SignedAzimuth>();
		using C = decltype(c);
		auto p = *C::Arguments::make({2}, {0});
		auto jet = prepare_jet(c, p);
		if (!jet)
			return false;
		auto v = linalg::make_vec<double, C::DomainType>(3., 4.);
		auto d = jet->jvp(v);
		auto w = linalg::euclidean_covector(linalg::make_vec(5., 7.));
		if (d.position[0] != 3 || d.position[1] != 8 || d.gram(1, 1) != 12 || d.density != 3 ||
		    linalg::pair(jet->vjp(w), v) != 71)
			return false;
		auto b = jet->vjp(w, linalg::identity<C::Local, double>(), 2);
		auto fd = difference(c, p, v, 1e-5);
		auto boundary = *C::Arguments::make({0}, {0});
		return fd && std::abs((*fd)[1] - 8) < 1e-7 && linalg::pair(b, v) == 89 && jet->second[1](0, 1) == -2 &&
		       !difference(c, boundary, v, 1e-4) && difference(c, boundary, v, 1e-4, calculus::Stencil::forward) &&
		       !prepare_jet(c, boundary);
	}
} // namespace almond::math::tests
