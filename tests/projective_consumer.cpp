#include "almond/math/ga/homogeneous.hpp"
#include "almond/math/geometry/camera.hpp"
#include "almond/math/geometry/collineation.hpp"
#include "almond/math/geometry/plucker.hpp"
#include "almond/math/geometry/projective.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		namespace pj = projective;
		template <typename T>
		auto classes() -> bool
		{
			using P = pj::Point<T>;
			const auto xyz = linalg::make_vec(T{2}, T{3}, T{4}, T{1});
			auto p = P::from_weight_last(xyz);
			auto q = P::from_weight_last(xyz * T{-2});
			auto ideal = P::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, T{}));
			auto near = P::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, std::numeric_limits<T>::epsilon()));
			if (!p || !q || !p->equivalent(*q) || p->representative()[0] != 1 || p->representative()[3] != 4 ||
			    !ideal->ideal() || ideal->cartesian().error() != NumericError::at_infinity || near->ideal() ||
			    near->cartesian().error() != NumericError::ill_conditioned || P::make({}))
				return false;
			if (!pj::Hyperplane<T>::from_weight_last(xyz)->equivalent(
					*pj::Hyperplane<T>::from_weight_last(xyz * T{-2})) ||
			    pj::Hyperplane<T>::make({}))
				return false;
			constexpr geometry::ClipConvention convention{};
			using Camera = geometry::frame::View;
			using Clip = geometry::ClipFrame<convention, Camera>;
			const auto projection = geometry::perspective_fov<convention>(T{1}, T{1}, T{1}, T{10});
			const auto clip = geometry::to_clip(
				*projection, geometry::Point<T, Camera>{linalg::make_vec<T, Camera>(T{1}, T{2}, T{-4})});
			auto v = pj::Point<T, Clip>::from_weight_last(clip);
			if (!v)
				return false;
			auto ndc = geometry::to_ndc(v->weight_last());
			if (!ndc || !v->cartesian())
				return false;
			for (std::size_t i = 0; i < 3; ++i)
				if (ndc->coordinates()[i] != v->cartesian()->coordinates()[i])
					return false;
			return !P::from_weight_last(xyz * std::numeric_limits<T>::infinity());
		}
		template <typename T>
		auto maps() -> bool
		{
			using P = pj::Point<T>;
			using H = pj::Hyperplane<T>;
			using V = pj::Space<3>;
			auto x = P::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, T{1}));
			auto y = P::from_weight_last(linalg::make_vec(T{1}, T{1}, T{}, T{1}));
			auto a = H::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, T{-1}));
			auto b = H::from_weight_last(linalg::make_vec(T{}, T{}, T{1}, T{}));
			auto c = H::from_weight_last(linalg::make_vec(T{}, T{1}, T{}, T{}));
			auto h = linalg::identity<V, T>();
			h(1, 0) = 2;
			auto transform = pj::Collineation<T>::make(h);
			if (!transform || !pj::incident(*x, *a) || pj::join(*x, *x) || pj::meet(*a, *a))
				return false;
			auto moved = transform->apply(*x);
			auto plane = transform->apply(*a);
			auto line = pj::join(*x, *y);
			if (!line || !moved || !plane || !pj::incident(*moved, *plane) ||
			    !plane->equivalent(*H::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, T{-3}))))
				return false;
			auto mapped = transform->apply(*line);
			auto intersect = pj::meet(*plane, *b);
			if (!mapped || !intersect || !pj::meet(*mapped, *c)->equivalent(*moved) ||
			    !pj::meet(*intersect, *c)->equivalent(*moved))
				return false;
			auto dual = transform->apply_dual(exterior::complement(line->expand()));
			auto primal = exterior::complement(mapped->expand());
			for (std::size_t i = 0; i < 6; ++i)
				if (std::abs(dual[i] - primal[i]) > P::epsilon)
					return false;
			h(3, 3) = 0;
			auto z = P::from_weight_last(linalg::make_vec(T{}, T{}, T{1}, T{}));
			if (pj::Collineation<T>::make(h) || pj::project(h, *z))
				return false;
			linalg::LinearMap<V, pj::Space<2>, T> projection;
			projection(1, 1) = projection(2, 2) = 1;
			auto ideal = pj::project(projection, *x);
			return ideal && ideal->ideal() && !pj::project(projection, *z);
		}
		template <typename T>
		auto lines() -> bool
		{
			using L = pj::Plucker<T>;
			using R = pj::LineRelation;
			using Line = ga::pga3::Line<T>;
			// e12 + e03 is not a line even though both terms are simple.
			constexpr typename Line::Coefficients nonsimple{{0, 0, 1, 1, 0, 0}};
			static_assert(ga::wedge(nonsimple, nonsimple).coefficient(15) == T{2});
			if (Line::from_coefficients(nonsimple))
				return false;
			const auto d = linalg::make_vec(T{1}, T{2}, T{3}), m = linalg::make_vec(T{4}, T{1}, T{-2});
			auto l = L::make(d, m);
			if (!l || l->dual().coefficients().coefficients() != std::array<T, 6>{4, 1, 3, -2, -2, 1} ||
			    L::from_exterior(l->primal())->dual().coefficients().coefficients() !=
			        l->dual().coefficients().coefficients())
				return false;
			const auto id = linalg::identity<VectorSpace<3>, T>();
			auto x = linalg::column(id, 0), y = linalg::column(id, 1), z = linalg::column(id, 2);
			auto a = L::make(x, {}), b = L::make(x, -z), c = L::make(z, x), ideal = L::make({}, z);
			if (!ideal || !ideal->ideal() || L::make({}, {}) || L::make(x, x) || L::make(z, z) ||
			    pj::intersect(*a, *a)->relation != R::coincident || pj::intersect(*a, *b)->relation != R::ideal ||
			    pj::intersect(*a, *c)->relation != R::skew ||
			    pj::intersect(*a, *L::make(y, {}))->relation != R::finite ||
			    pj::intersect(*a, *ideal)->relation != R::ideal)
				return false;
			auto rotation = linalg::UnitQuat<T>::from_axis_angle(z, T{1});
			auto t = x + z;
			auto motor = ga::pga3::Motor<T>::make({*rotation, geometry::Displacement<T>{t}});
			auto result = ga::pga3::apply(*motor, l->dual());
			if (!result)
				return false;
			L moved{*result};
			const auto rd = linalg::rotate(*rotation, d), rm = linalg::rotate(*rotation, m) + linalg::cross(t, rd);
			for (std::size_t i = 0; i < 3; ++i)
				if (std::abs(moved.direction()[i] - rd[i]) > pj::Point<T>::epsilon ||
				    std::abs(moved.moment()[i] - rm[i]) > pj::Point<T>::epsilon)
					return false;
			auto p = ga::pga3::Point<T>::make(y), q = ga::pga3::Point<T>::make(y + x);
			auto joined = ga::pga3::join(*ga::pga3::apply(*motor, *p), *ga::pga3::apply(*motor, *q));
			auto acted = ga::pga3::apply(*motor, *ga::pga3::join(*p, *q));
			for (std::size_t i = 0; i < 6; ++i)
				if (std::abs(joined->coefficients().coefficients()[i] - acted->coefficients().coefficients()[i]) >
				    pj::Point<T>::epsilon)
					return false;
			return true;
		}
		template <typename T>
		auto bridges() -> bool
		{
			auto p = pj::Point<T>::from_weight_last(linalg::make_vec(T{-2}, T{-4}, T{-6}, T{-2}));
			auto h = pj::Hyperplane<T>::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, T{-1}));
			auto a = pj::to_pga(*p);
			auto b = pj::to_pga(*h);
			if (!a || !b || ga::pga3::incidence(*b, *a) != 0)
				return false;
			auto x = pj::from_pga(*a);
			auto y = pj::from_pga(*b);
			auto q = pj::Point<T>::from_weight_last(linalg::make_vec(T{1}, T{}, T{}, T{1}));
			auto line = pj::Plucker<T>::from_exterior(pj::join(*p, *q)->expand());
			return x && y && x->equivalent(*p) && y->equivalent(*h) && pj::incident(*x, *y) && line &&
			       pj::meet(*exterior::Blade<pj::Space<3>, 2, T>::make(line->primal()),
			                *pj::Hyperplane<T>::from_weight_last(linalg::make_vec(T{}, T{1}, T{}, T{-2})))
			           ->equivalent(*p);
		}
	} // namespace
	auto projective_consumer() -> bool
	{
		return bridges<float>() && bridges<double>() && lines<float>() && lines<double>() && maps<float>() &&
		       maps<double>() && classes<float>() && classes<double>();
	}
} // namespace almond::math::tests
