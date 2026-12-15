#include <cmath>
#include <numbers>
#include <variant>

#include "almond/math/ga/cga3.hpp"
#include "runtime_cases.hpp"

namespace
{
	auto round_queries() -> bool
	{
		using namespace almond::math;
		namespace cg = ga::cga3;
		namespace g = geometry;
		using Algebra = ga::Cga3<>;
		using Dense = ga::Multivector<Algebra, double>;
		const auto at = [](double x, double y, double z)
		{
			return g::Point<double>{linalg::make_vec(x, y, z)};
		};
		const auto center = *cg::Point<double>::make(at(0, 0, 0));
		const auto sphere = *cg::Sphere<double>::make(center, 2.0);
		const auto x = g::Direction<double>{linalg::make_vec(1.0, 0.0, 0.0)};
		const auto axis = *g::UnitDirection<double>::make(x);
		const auto secant = cg::intersect(sphere, *g::Line<double>::make(at(4, 0, 0), axis));
		const auto tangent = cg::intersect(sphere, *g::Line<double>::make(at(4, 2, 0), axis));
		const auto outside = cg::intersect(sphere, *g::Line<double>::make(at(4, 3, 0), axis));
		const auto normal = g::Normal<double>{linalg::make_vec(0.0, 0.0, 1.0)};
		const auto circle = *cg::Circle<double>::make(center, normal, 2.0);
		const auto contact = cg::evaluate(circle, x, std::numbers::pi / 2.0);
		if (!secant || !tangent || !outside || !contact)
		{
			return false;
		}

		// clifford.tools.g3c.sphere_line_intersect tests the scalar square of the meet.
		// This fixture constructs that point pair from conformal blades independently of the Cartesian solver.
		Dense pseudoscalar;
		pseudoscalar.at({31}) = 1.0;
		const auto infinity = ga::to_dense(cg::n_infinity<double, void>());
		const auto dual_sphere = ga::to_dense(*cg::up(center)) - scale(infinity, 2.0);
		const auto pair_square = [&](double y)
		{
			const auto a = ga::to_dense(*cg::up(*cg::Point<double>::make(at(4, y, 0))));
			const auto b = ga::to_dense(*cg::up(*cg::Point<double>::make(at(5, y, 0))));
			const auto line = ga::wedge(ga::wedge(a, b), infinity);
			const auto dual_line = ga::geometric_product(pseudoscalar, line);
			const auto pair = ga::geometric_product(pseudoscalar, ga::wedge(dual_sphere, dual_line));
			return ga::geometric_product(pair, pair).at({0});
		};
		return secant->at(0) && secant->at(1) && secant->at(0)->distance == -6.0 && secant->at(1)->distance == -2.0 &&
		       tangent->at(0) && !tangent->at(1) && tangent->at(0)->distance == -4.0 && !outside->at(0) &&
		       pair_square(0.0) > 0.0 && pair_square(2.0) == 0.0 && pair_square(3.0) < 0.0 &&
		       linalg::distance(contact->contact().cartesian().coordinates(), at(0, 2, 0).coordinates()) < 1e-14 &&
		       linalg::distance(contact->tangent().coordinates(), linalg::make_vec(-2.0, 0.0, 0.0)) < 1e-14 &&
		       !cg::evaluate(circle, g::Direction<double>{normal.coordinates()}, 0.0);
	}
} // namespace

auto almond::math::tests::cga3_consumer() -> bool
{
	using namespace almond::math;
	const auto origin = ga::cga3::Point<float>::make(geometry::Point<float>{});
	if (!origin)
	{
		return false;
	}
	const auto inversion = ga::cga3::ConformalMap<float>::inversion(*origin, 1.f);
	if (!inversion)
	{
		return false;
	}
	const auto image = apply(*inversion, *origin);
	return image && std::holds_alternative<ga::cga3::PointAtInfinity<void>>(*image) && round_queries();
}
