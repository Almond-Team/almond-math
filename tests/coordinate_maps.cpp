#include "almond/math/coordinates/chart.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		template <class C>
		bool check(C map, const typename C::Arguments& p, const typename C::Position& expected)
		{
			auto x = map.evaluate(p);
			if (!x)
				return false;
			auto back = map.inverse(*x);
			if (!back)
				return false;
			for (std::size_t i = 0; i < C::DomainType::dimension; ++i)
				if (std::abs(back->components()[i] - p.components()[i]) > 1e-10)
					return false;
			for (std::size_t i = 0; i < C::Position::dimension; ++i)
				if (std::abs(x->coordinates()[i] - expected.coordinates()[i]) > 1e-10)
					return false;
			return map.differential(p).has_value();
		}
	} // namespace
	bool coordinate_maps()
	{
		using P = geometry::Point<double, void, 2>;
		using Q = geometry::Point<double>;
		using A = Cartesian<2>;
		const auto h = std::numbers::pi / 2;
		const auto x = linalg::make_vec(2., 0.);
		const auto sp = spherical();
		auto p = Coordinates<Spherical<>>::make({2}, {h}, {0});
		auto j = sp.differential(*p);
		linalg::LinearMap<A::Space, VectorSpace<2>, double> m;
		m(0, 0) = m(0, 1) = m(1, 1) = 1;
		const auto cp = *Coordinates<A>::make({2}, {0});
		return check(cartesian<2>(), cp, P{x}) && check(affine<A>(P{x}, m), cp, P{linalg::make_vec(4., 0.)}) &&
		       check(polar(), *Coordinates<Polar<>>::make({2}, {-h}), P{linalg::make_vec(0., -2.)}) &&
		       check(cylindrical(), *Coordinates<Cylindrical<>>::make({2}, {h}, {4}),
		             Q{linalg::make_vec(0., 2., 4.)}) &&
		       check(sp, *p, Q{linalg::make_vec(2., 0., 0.)}) && j && std::abs((*j)(2, 1) + 2) < 1e-12 &&
		       std::abs((*j)(1, 2) - 2) < 1e-12 && !sp.inverse(Q{linalg::make_vec(0., 0., 1.)}) &&
		       !polar().inverse(P{}) && sp.evaluate(*Coordinates<Spherical<>>::make({1}, {0}, {h})).has_value();
	}
} // namespace almond::math::tests
