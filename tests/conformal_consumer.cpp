#include "almond/math/ga/cga3/action.hpp"
#include "almond/math/ga/cga3/construction.hpp"
#include "almond/math/ga/cga3/coordinates.hpp"
#include "almond/math/ga/cga3/embedding.hpp"
#include "almond/math/ga/cga3/intersections.hpp"
#include "almond/math/ga/cga3/objects.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		namespace cg = ga::cga3;
		template <typename T>
		using Vec = linalg::Vec3<T>;
		template <typename T>
		auto point(Vec<T> v)
		{
			return *cg::Point<T>::make(geometry::Point<T>{v});
		}
		template <typename T>
		constexpr T eps = 256 * std::numeric_limits<T>::epsilon();
		template <typename T>
		auto lifts() -> bool
		{
			const auto x = linalg::make_vec(T{1}, T{2}, T{3}), y = linalg::make_vec(T{4}, T{6}, T{3});
			auto inf = cg::null_coordinates(cg::n_infinity<T>());
			for (auto offset : {T{}, T{1048576}})
			{
				const auto shift = linalg::make_vec(offset, offset, -offset);
				const geometry::Point<T> origin{shift};
				auto p = point(x + shift), q = point(y + shift);
				auto a = cg::lift_null(p, origin), b = cg::lift_null(q, origin);
				if (!a || !b || cg::pairing(*a, *a) != 0 || cg::pairing(*a, *inf) != -1 ||
				    -2 * cg::pairing(*a, *b) != 25)
					return false;
				auto v = cg::orthogonal_coordinates(*a);
				if (!v || cg::null_coordinates(*v)->at({3}) != 1 ||
				    cg::try_down(*a, origin)->cartesian().coordinates()[0] != shift[0] + 1)
					return false;
				if constexpr (std::same_as<T, float>)
					if (offset != 0)
					{
						auto raw = cg::lift_null(p);
						if (!raw || cg::orthogonal_coordinates(*raw) || cg::up(p) || !cg::try_down(*raw))
							return false;
					}
			}
			return !cg::try_down(*inf);
		}
		template <typename T>
		auto bridges() -> bool
		{
			const auto x = linalg::make_vec(T{1}, T{}, T{}), p = linalg::make_vec(T{2}, T{3}, T{4});
			auto plane = ga::pga3::Plane<T>::make(geometry::Normal<T>{x}, T{-2});
			auto point = ga::pga3::Point<T>::make(p);
			const auto e = cg::embed_pga<1>(plane->coefficients());
			const auto t = cg::embed_pga<3>(point->coefficients());
			static_assert(std::same_as<std::remove_cv_t<decltype(t)>, ga::Homogeneous<ga::Cga3<>, 3, T>>);
			const auto v = cg::lift_finite(*point);
			return t.coefficient(7) == 1 && v && e.coefficient(8) == 2 && e.coefficient(16) == 2 &&
			       ga::geometric_product(e, *v).coefficient(0) == 0 &&
			       !cg::lift_finite(*ga::pga3::Point<T>::make(p, T{}));
		}
		template <int Grade, typename Obj>
		auto round_trip(const Obj& x) -> bool
		{
			auto a = cg::encode_opns(x);
			auto b = cg::encode_ipns(x);
			if (!a || !b || std::popcount(a->support.front()) != Grade ||
			    std::popcount(b->support.front()) != 5 - Grade || cg::to_opns(*b).coefficients() != a->coefficients())
				return false;
			using T = typename decltype(a)::value_type::coefficient_type;
			for (auto& coefficient : a->coefficients())
				coefficient *= T{-3};
			auto decoded = cg::decode_opns(*a);
			auto direct = cg::decode_ipns(*b);
			if (!decoded || !direct || !std::holds_alternative<Obj>(*direct) || !std::holds_alternative<Obj>(*decoded))
				return false;
			auto again = cg::encode_ipns(std::get<Obj>(*decoded));
			if (!again)
				return false;
			std::size_t pivot{};
			for (std::size_t i = 0; i < b->support.size(); ++i)
				if (std::abs(b->coefficients()[i]) > std::abs(b->coefficients()[pivot]))
					pivot = i;
			const T ratio = again->coefficients()[pivot] / b->coefficients()[pivot];
			if (std::abs(ratio) < eps<T>)
				return false;
			for (std::size_t i = 0; i < b->support.size(); ++i)
				if (std::abs(again->coefficients()[i] - ratio * b->coefficients()[i]) > eps<T>)
					return false;
			return true;
		}
		template <typename T>
		auto objects() -> bool
		{
			const auto x = linalg::make_vec(T{1}, T{}, T{}), y = linalg::make_vec(T{}, T{1}, T{}),
					   z = linalg::cross(x, y);
			const auto p = point(x), q = point(y);
			const auto line = geometry::Line<T>::through(p.cartesian(), q.cartesian());
			const auto plane = geometry::Plane<T>::make(geometry::Normal<T>{z}, T{-2});
			const auto sphere = cg::Sphere<T>::make(p, T{2});
			const auto circle = cg::Circle<T>::make(p, geometry::Normal<T>{z}, T{2});
			auto imaginary =
				ga::wedge(ga::wedge(cg::ConformalVector<T>{{1, 0, 0, 0, 0}}, cg::ConformalVector<T>{{0, 1, 0, 0, 0}}),
				          cg::ConformalVector<T>{{0, 0, 0, 0, 1}});
			auto invalid = cg::decode_ipns(imaginary);
			ga::Homogeneous<ga::Cga3<>, 2, T> nonsimple;
			nonsimple.coefficients()[0] = nonsimple.coefficients()[5] = 1;
			return !invalid && invalid.error() == NumericError::imaginary && !cg::decode_ipns(nonsimple) &&
			       !cg::decode_ipns(cg::ConformalVector<T>{}) && !cg::encode_opns(cg::PointPair<T>{p, p}) &&
			       round_trip<2>(cg::PointPair<T>{p, q}) && round_trip<3>(*circle) && round_trip<3>(*line) &&
			       round_trip<4>(*sphere) && round_trip<4>(*plane);
		}
		template <typename T>
		auto constructions() -> bool
		{
			const auto x = linalg::make_vec(T{1}, T{}, T{}), y = linalg::make_vec(T{}, T{1}, T{}),
					   z = linalg::cross(x, y);
			const auto p = point(x), q = point(-x), r = point(y), s = point(z);
			auto sphere = cg::sphere_through(p, q, r, s);
			if (!sphere || std::abs(sphere->radius() - 1) > eps<T> ||
			    linalg::length(sphere->center().cartesian().coordinates()) > eps<T> ||
			    cg::sphere_through(p, q, r, point(-y)))
				return false;
			auto plane = cg::tangent_at(*sphere, s);
			if (!plane || std::abs(plane->offset() + 1) > eps<T> ||
			    std::abs(plane->normal().coordinates()[2] - 1) > eps<T> || cg::tangent_at(*sphere, sphere->center()))
				return false;
			auto circle = cg::Circle<T>::through(p, q, r);
			auto line = cg::line_through(p, q);
			auto flat = cg::plane_through(p, q, r);
			if (!circle || !line || !flat || cg::line_through(p, p) || cg::plane_through(p, p, r) ||
			    cg::Circle<T>::through(p, p, q))
				return false;
			auto incident = [&](auto object, auto probe)
			{
				auto blade = cg::encode_opns(object);
				return blade && cg::incident_opns(*blade, probe).value_or(false);
			};
			return incident(*sphere, s) && incident(*plane, s) && incident(*circle, p) && !incident(*circle, s) &&
			       incident(*line, q) && incident(*flat, r) && !incident(*flat, s) &&
			       cg::tangent_at(*circle, p).has_value();
		}
		template <typename T>
		auto intersections() -> bool
		{
			using K = cg::IntersectionKind;
			const auto x = linalg::make_vec(T{1}, T{}, T{}), z = linalg::make_vec(T{}, T{}, T{1});
			for (T r : {T{1} / 1024, T{1}, T{1024}})
			{
				const auto sphere = [&](T d)
				{
					return *cg::Sphere<T>::make(point(x * (r * d)), r);
				};
				const auto plane = [&](Vec<T> n, T h)
				{
					return *geometry::Plane<T>::make(geometry::Normal<T>{n * T{-3}}, 3 * h * r);
				};
				auto s = sphere(0);
				auto a = cg::intersect(s, sphere(1));
				if (!a || a->kind != K::real || cg::intersect(s, s)->kind != K::coincident ||
				    cg::intersect(s, sphere(3))->kind != K::imaginary ||
				    cg::intersect(s, sphere(2))->kind != K::tangent)
					return false;
				auto cross = std::get<cg::Circle<T>>(a->value);
				if (std::abs(cross.radius() / r - std::sqrt(T{0.75})) > eps<T> ||
				    std::abs(cross.center().cartesian().coordinates()[0] / r - T{0.5}) > eps<T>)
					return false;
				auto b = cg::intersect(s, plane(z, 0)), t = cg::intersect(s, plane(z, 1));
				if (!b || b->kind != K::real || t->kind != K::tangent ||
				    cg::intersect(s, plane(z, 2))->kind != K::imaginary ||
				    std::abs(std::get<cg::Point<T>>(t->value).cartesian().coordinates()[2] - r) > eps<T> * r)
					return false;
				auto circle = std::get<cg::Circle<T>>(b->value);
				auto chord = cg::intersect(circle, plane(x, 0));
				if (circle.radius() != r || chord->kind != K::real ||
				    cg::intersect(circle, plane(x, 1))->kind != K::tangent ||
				    cg::intersect(circle, plane(x, 2))->kind != K::imaginary ||
				    cg::intersect(circle, plane(z, 0))->kind != K::coincident ||
				    cg::intersect(circle, plane(z, 1))->kind != K::imaginary)
					return false;
				auto pair = std::get<cg::PointPair<T>>(chord->value);
				if (std::abs(pair.first.cartesian().coordinates()[1] - pair.second.cartesian().coordinates()[1]) !=
				    2 * r)
					return false;
			}
			return !geometry::Plane<T>::make({}, 0) && !cg::Sphere<T>::make(point(x), 0) &&
			       !cg::Circle<T>::make(point(x), {}, 1);
		}
		template <typename T>
		auto actions() -> bool
		{
			using Map = cg::ConformalMap<T>;
			auto x = linalg::make_vec(T{1}, T{}, T{}), z = linalg::make_vec(T{}, T{}, T{1});
			auto sphere = cg::Sphere<T>::make(point(x), 1);
			auto circle = cg::Circle<T>::make(point(x), geometry::Normal<T>{z}, 1);
			auto plane = geometry::Plane<T>::make(geometry::Normal<T>{x}, 0);
			auto reflection = Map::reflection(*plane);
			auto mapped = cg::apply(*reflection, *sphere);
			auto flipped = std::get<cg::Sphere<T>>(*mapped);
			if (flipped.radius() != 1 || flipped.center().cartesian().coordinates()[0] != -1 ||
			    linalg::determinant(reflection->orthogonal_matrix()) >= 0)
				return false;
			auto inversion = Map::inversion(point(Vec<T>{}), 1);
			auto raw = inversion->matrix() * 3.;
			auto map = Map::from_matrix(raw);
			raw(1, 1) *= 2;
			if (!map || Map::from_matrix(raw) || Map::from_matrix({}) || map->norm_factor() != 3)
				return false;
			auto line = cg::apply(*map, *circle);
			if (!line || !std::holds_alternative<geometry::Line<T>>(*line))
				return false;
			const auto l = std::get<geometry::Line<T>>(*line);
			if (l.origin().coordinates()[0] != T{0.5} || l.origin().coordinates()[2] != 0)
				return false;
			auto back = cg::apply(*map, l);
			if (!back || !std::holds_alternative<cg::Circle<T>>(*back))
				return false;
			auto restored = std::get<cg::Circle<T>>(*back);
			if (std::abs(restored.radius() - 1) > eps<T> ||
			    linalg::length(restored.center().cartesian().coordinates() - x) > eps<T>)
				return false;
			auto a = cg::transform_blade(*map, *cg::encode_opns(*circle));
			auto b = cg::transform_blade(*map, *cg::encode_ipns(*circle));
			if (!a || !b || !std::holds_alternative<geometry::Line<T>>(*cg::decode_opns(*a)))
				return false;
			const auto dual = cg::to_ipns(*a);
			for (std::size_t i = 0; i < b->support.size(); ++i)
				if (std::abs(dual.coefficients()[i] + b->coefficients()[i]) > eps<T>)
					return false;
			auto flat = cg::apply(*map, *sphere);
			auto second = cg::apply(*map, std::get<geometry::Plane<T>>(*flat));
			if (!second || std::abs(std::get<cg::Sphere<T>>(*second).radius() - 1) > eps<T>)
				return false;
			auto tangent = cg::TangentAt<T>::make(point(x * T{2}), geometry::Displacement<T>{x + z});
			auto image = cg::apply(*map, *tangent);
			return image && linalg::length(image->tangent().coordinates() - (z - x) * T{0.25}) < eps<T> &&
			       std::holds_alternative<cg::PointAtInfinity<void>>(*cg::apply(*map, point(Vec<T>{})));
		}
	} // namespace
	auto conformal_consumer() -> bool
	{
		return actions<float>() && actions<double>() && intersections<float>() && intersections<double>() &&
		       constructions<float>() && constructions<double>() && objects<float>() && objects<double>() &&
		       bridges<float>() && bridges<double>() && lifts<float>() && lifts<double>();
	}
} // namespace almond::math::tests
