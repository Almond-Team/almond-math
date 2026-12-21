#include "almond/math/coordinates/atlas.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		bool slices()
		{
			constexpr auto half = std::numbers::pi / 2;
			auto h = hyperspherical<4>();
			auto p = *Coordinates<Hyperspherical<4>>::make({2}, {half}, {half}, {0});
			auto x = h.evaluate(p);
			if (!x || std::abs(x->coordinates()[2] - 2) > 1e-12)
				return false;
			auto back = h.inverse(*x);
			if (!back || linalg::dot(back->components() - p.components(), back->components() - p.components()) > 1e-24)
				return false;
			auto s = restrict_axes<2, 1>(spherical(), *Coordinates<Spherical<>>::make({2}, {half}, {0}));
			auto q = *decltype(s)::Arguments::make({0}, {half});
			auto j = s.differential(q);
			if (!j || std::abs((*j)(2, 1) + 2) > 1e-12 || std::abs((*j)(1, 0) - 2) > 1e-12)
				return false;
			auto line = restrict_axes<0>(s, q);
			auto curve = line.evaluate(*decltype(line)::Arguments::make({half}));
			using D = Cartesian<2>;
			auto f = chart<D, 3>(
				[](const auto& y)
				{
					return linalg::make_vec(y[0], y[1], y[0] * y[1]);
				},
				nullptr,
				[](const auto& y)
				{
					return y[0] > 0;
				});
			auto a = decltype(f)::Arguments::make({2}, {3});
			return curve && std::abs(curve->coordinates()[1] - 2) < 1e-12 && (*f.differential(*a))(2, 0) == 3 &&
			       f.inverse(*f.evaluate(*a)).error() == NumericError::unavailable &&
			       !f.evaluate(*decltype(f)::Arguments::make({-1}, {1}));
		}
	} // namespace
	bool chart_atlas()
	{
		Atlas atlas{polar<>(), cartesian<2>(), polar<double, void, SignedAzimuth>()};
		auto p = *Coordinates<Polar<>>::make({2}, {std::numbers::pi / 2});
		auto t = atlas.change<0, 1>(p);
		if (!t)
			return false;
		auto u = atlas.change<1, 0>(t->point);
		if (!u)
			return false;
		auto v = linalg::make_vec<double, Polar<>>(3., 4.);
		auto w = linalg::euclidean_covector(linalg::make_vec<double, Cartesian<2>>(5., 7.));
		auto a = t->push(v);
		auto b = u->push(a);
		const auto seam = *Coordinates<Cartesian<2>>::make({2}, {0});
		return slices() && std::abs(a[0] + 8) < 1e-12 && std::abs(a[1] - 3) < 1e-12 &&
		       std::abs(linalg::pair(w, a) - linalg::pair(t->pull(w), v)) < 1e-12 &&
		       linalg::dot(b - v, b - v) < 1e-24 && atlas.change<1, 0>(seam).error() == NumericError::branch_cut &&
		       atlas.change<1, 2>(seam).has_value();
	}
} // namespace almond::math::tests
